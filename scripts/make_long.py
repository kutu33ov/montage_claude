#!/usr/bin/env python3
"""Cut a LONG horizontal (YouTube 16:9) video — documentary-essay style.

Same standards as make_short.py (pauses cut by audio silence + word guard, last take only via "parts",
voice mono in the centre, −14 LUFS, smooth start, decode-safe single queue), but:
  * 16:9 output (1920x1080, fps from config), framing = the source itself; punch-in to a closer framing on
    real cuts (two framings alternate, like a two-camera interview) + very slow drift;
  * calmer pause cutting (bigger min_pause / pads by default);
  * captions everywhere in the "typewriter plate" look: JetBrains Mono, black text on white plates,
    word-by-word (the plate grows as words are spoken), lower-left; "big" phrases get a large centred plate;
  * documentary inserts drawn on black: "broll" (public-domain art/photo, slow push-in, source label) and
    "cards" (a spoken sentence typed on screen word by word, synced to the voice) and a cold-open title;
  * voice chain: high-pass, light denoise, compressor, de-esser, loudnorm (owner asked for compression).

Usage: make_long.py config.json [--dry] [--preview A:B]   (preview = render only output seconds A..B)

Config (see projects/long1/long.json):
  src, transcript, silences, faces, workdir, outdir, id, fps, crf,
  parts [[a, b], ...]              source time, in order (keep the LAST take of every phrase)
  min_pause 0.5, pad_in 0.12, pad_out 0.2, smooth_start 5.0, zoom 1.22, drift 0.025
  cap {size, margin_l, margin_v, max_chars, big: ["я ничего не делаю", ...]}
  title {text, img, dur, label}    cold open: title typed over a picture for the first `dur` seconds
  broll [{img, at (source t) | word (+after), dur, label}]
  cards [{from, to (source t), source?}]   the words spoken in [from, to] are typed on black (no captions then)
  voice {denoise: 8, comp: true}, music {file, volume_db} | null, click_db (card typing clicks) or null
"""
import json, os, re, subprocess, sys
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
C = json.load(open(sys.argv[1]))
SRC, FPS = C['src'], int(C.get('fps', 60))
W, H = 1920, 1080
FONT_DIR = '/usr/share/fonts/truetype/jetbrains-mono'
FONT_B = f'{FONT_DIR}/JetBrainsMono-Bold.ttf'
FONT_R = f'{FONT_DIR}/JetBrainsMono-Medium.ttf'
wd, od = C['workdir'], C['outdir']; os.makedirs(wd, exist_ok=True); os.makedirs(od, exist_ok=True)
VID = C.get('id', 'long')

# ---------------- words ----------------
tr = json.load(open(C['transcript']))
ALL = sorted((w for seg in tr for w in seg['words']), key=lambda w: w['s'])
for w in ALL:
    if w['e'] - w['s'] < 0.04: w['e'] = w['s'] + 0.15
fixes = {k.lower(): v for k, v in C.get('fixes', {}).items()}
for w in ALL:
    key = re.sub(r'[^\w\-]', '', w['w'].lower())
    w['t'] = fixes.get(key, re.sub(r'[.,!?…«»"]', '', w['w'].strip()).lower())
parts = [list(p) for p in C['parts']]
# whisper stretches a word over a following/preceding pause («я» 43.63-44.55 with silence 43.70-44.45):
# move the word edge out of a long pause so captions appear on time and the cut isn't blocked by the word guard
for w in ALL:
    for a, b in json.load(open(C['silences'])):
        if b - a > 0.3 and w['s'] < a and b < w['e']:
            if a - w['s'] < 0.15: w['s'] = b - 0.05
            elif w['e'] - b < 0.15: w['e'] = a + 0.05

# never clip the last word of a part (whisper end times are early)
sil0 = json.load(open(C['silences']))
for p in parts:
    if len(p) > 2: continue
    last = max((i for i, w in enumerate(ALL) if w['s'] < p[1] - 0.05), default=None)
    if last is None: continue
    w = ALL[last]
    if p[1] < w['e'] + 0.3:
        q = [a for a, b in sil0 if w['e'] - 0.1 <= a <= w['e'] + 0.6]
        nxt = ALL[last + 1]['s'] if last + 1 < len(ALL) else w['e'] + 0.4
        p[1] = max(p[1], q[0] + 0.2 if q else min(w['e'] + 0.3, nxt - 0.02))
parts = [p[:2] for p in parts]

# ---------------- keep intervals: cut pauses (calmer than shorts) ----------------
MINP, PAD_IN, PAD_OUT = C.get('min_pause', 0.5), C.get('pad_in', 0.12), C.get('pad_out', 0.2)
sil = list(sil0)
# street / café ambience: silencedetect finds little -> also use gaps between words
gaps = [[a['e'] + 0.1, b['s'] - 0.06] for a, b in zip(ALL, ALL[1:]) if b['s'] - a['e'] > MINP]
sil = sorted(sil + [g for g in gaps if not any(x[0] <= g[0] and g[1] <= x[1] for x in sil)])
keeps = []
for ps, pe in parts:
    cur = ps
    for a, b in sil:
        if b <= ps or a >= pe: continue
        if any(x <= a and b <= y for x, y in C.get('keep_pauses', [])): continue   # his own timing (gags) stays
        a2, b2 = a + PAD_OUT, b - PAD_IN
        # word guard: a pause lying wholly inside a normal-length word is a stop consonant, not a pause
        if any(w['e'] - w['s'] <= 1.0 and w['s'] + 0.08 < a and b < w['e'] - 0.08 for w in ALL): continue
        if b2 - a2 < MINP - 0.25: continue
        if a2 > cur: keeps.append([cur, min(a2, pe)])
        cur = max(cur, b2)
    if cur < pe: keeps.append([cur, pe])
for c in C.get('cut', []):
    new = []
    for s, e in keeps:
        if e <= c[0] or s >= c[1]: new.append([s, e])
        else:
            if s < c[0]: new.append([s, c[0]])
            if e > c[1]: new.append([c[1], e])
    keeps = new
keeps = [k for k in keeps if k[1] - k[0] > 0.12]
keeps = [k for k in keeps if any(w['s'] < k[1] - 0.05 and w['e'] > k[0] + 0.05 for w in ALL)]   # no wordless pieces
SMOOTH = C.get('smooth_start', 5.0)          # whole first sentence without jump cuts
m_, acc = [], 0.0
for k in keeps:
    if m_ and acc < SMOOTH and k[0] - m_[-1][1] < 1.2: acc += k[1] - m_[-1][1]; m_[-1] = [m_[-1][0], k[1]]
    else: m_.append(list(k)); acc += k[1] - k[0]
keeps = m_
words = [w for w in ALL if any(s - 0.08 <= w['s'] < e - 0.05 for s, e in keeps)]
words = [w for w in words if not any(c[0] <= (w['s'] + w['e']) / 2 <= c[1] for c in C.get('cut', []))]

def src2out(t):
    acc = 0.0
    for s, e in keeps:
        if t < s: return acc
        if t <= e: return acc + (t - s)
        acc += e - s
    return acc
TOTAL = sum(e - s for s, e in keeps)

# ---------------- framing: face per segment, two framings alternate on real cuts ----------------
faces = np.array(json.load(open(C['faces'])))
ZOOM, DRIFT = C.get('zoom', 1.22), C.get('drift', 0.025)
def face_at(s, e):
    f = faces[(faces[:, 0] >= s - 0.5) & (faces[:, 0] <= e + 0.5)] if len(faces) else []
    if len(f) == 0:
        f = faces[np.argsort(np.abs(faces[:, 0] - (s + e) / 2))[:3]]
    return float(np.median(f[:, 1])), float(np.median(f[:, 2])), float(np.median(f[:, 3]))
def box(z, cx, cy, fw):
    w, h = W / z, H / z
    x = min(max(cx - w / 2, 0), W - w)
    y = min(max(cy - 0.40 * h, 0), H - h)        # eyes a bit above the middle, headroom kept
    return x, y, w, h
plan, zoomed, acc = [], False, 0.0
for i, (s, e) in enumerate(keeps):
    gap = s - keeps[i - 1][1] if i else 0
    if i and gap > 0.6 and acc >= SMOOTH and keeps[i - 1][1] - keeps[i - 1][0] > 1.0: zoomed = not zoomed
    if i and gap > 3.0: zoomed = False          # a new place / new clip starts on the wide framing
    plan.append((s, e, ZOOM if zoomed else 1.0, face_at(s, e)))
    acc += e - s

# ---------------- text helpers (typewriter plates) ----------------
_fonts = {}
def font(size, bold=True):
    k = (size, bold)
    if k not in _fonts: _fonts[k] = ImageFont.truetype(FONT_B if bold else FONT_R, size)
    return _fonts[k]
def plate_lines(draw, lines, size, anchor_xy, align='center', pad=(14, 8), gap=12, bold=True):
    """white plates with black text, one per line; anchor = (x, y_top) — x is centre or left edge"""
    f = font(size, bold); x0, y = anchor_xy
    asc, desc = f.getmetrics(); lh = asc + desc
    for ln in lines:
        if ln:
            tw = draw.textlength(ln, font=f)
            x = x0 - tw / 2 if align == 'center' else x0
            draw.rectangle([x - pad[0], y - pad[1], x + tw + pad[0], y + lh + pad[1] - 4], fill=(255, 255, 255, 255))
            draw.text((x, y), ln, font=f, fill=(0, 0, 0, 255))
        y += lh + 2 * pad[1] + gap
    return y
def wrap(text, size, maxw, bold=True):
    f = font(size, bold); d = ImageDraw.Draw(Image.new('L', (1, 1)))
    out, cur = [], ''
    for wd_ in text.split():
        t = (cur + ' ' + wd_).strip()
        if d.textlength(t, font=f) > maxw and cur: out.append(cur); cur = wd_
        else: cur = t
    if cur: out.append(cur)
    return out

# ---------------- overlays: title / broll / cards ----------------
def load_img(p):
    im = cv2.imread(p, cv2.IMREAD_COLOR)
    if im is None: im = cv2.cvtColor(np.array(Image.open(p).convert('RGB')), cv2.COLOR_RGB2BGR)
    return im
def anchor_out(o):
    if 'out' in o: return float(o['out'])
    if 'word' in o:
        aft = o.get('after', 0)
        w = next(w for w in words if w['s'] >= aft and w['t'].startswith(o['word'].lower()))
        return src2out(w['s']) + o.get('offset', 0)
    return src2out(o['at'])
OV = []   # (t0, t1, kind, data)
if C.get('title'):
    T = C['title']; OV.append((0.0, T.get('dur', 3.2), 'title', T))
for b in C.get('broll', []):
    t0 = anchor_out(b); OV.append((t0, min(TOTAL, t0 + b.get('dur', 2.6)), 'broll', b))
NOCAP = []
for cd in C.get('cards', []):
    ws = [w for w in words if cd['from'] - 0.05 <= w['s'] <= cd['to']]
    t0 = src2out(ws[0]['s']) - 0.25; t1 = src2out(ws[-1]['e']) + cd.get('hold', 0.6)
    cws = [(src2out(w['s']), w['w'].strip()) for w in ws]
    cws[-1] = (cws[-1][0], cws[-1][1].rstrip(',;:—'))     # «…с задачей» — no comma before the closing quote
    OV.append((t0, t1, 'card', dict(cd, ws=cws)))
    NOCAP.append((t0, t1))
OV.sort(key=lambda o: o[0])
_imgcache = {}
def fitted(p, maxw, maxh):
    k = (p, maxw, maxh)
    if k not in _imgcache:
        im = load_img(p); h, w = im.shape[:2]; s = min(maxw / w, maxh / h)
        _imgcache[k] = cv2.resize(im, (int(w * s * 1.08), int(h * s * 1.08)), interpolation=cv2.INTER_AREA)
    return _imgcache[k]
def picture_frame(p, prog, maxw=1500, maxh=880, full=False):
    """picture on black, slow push-in 1.00 -> 1.06 (the cached image is 8 % larger than the frame box)"""
    bg = np.zeros((H, W, 3), np.uint8)
    big = fitted(p, W if full else maxw, H if full else maxh)
    z = 1.0 + 0.06 * prog
    bh, bw = big.shape[:2]; s = z / 1.08 / 1.0
    tw, th = int(bw * s / 1.0), int(bh * s / 1.0)
    im = cv2.resize(big, (tw, th), interpolation=cv2.INTER_AREA)
    if full:   # cover the frame
        sc = max(W / tw, H / th); im = cv2.resize(im, (int(tw * sc) + 1, int(th * sc) + 1)); th, tw = im.shape[:2]
    x, y = (W - tw) // 2, (H - th) // 2
    xs, ys = max(0, -x), max(0, -y); x, y = max(0, x), max(0, y)
    hh, ww = min(th - ys, H - y), min(tw - xs, W - x)
    bg[y:y + hh, x:x + ww] = im[ys:ys + hh, xs:xs + ww]
    return bg
def rgba_over(frame, rgba):
    a = rgba[:, :, 3:4].astype(np.float32) / 255.0
    frame[:] = (frame * (1 - a) + rgba[:, :, 2::-1][:, :, :3] * a).astype(np.uint8)   # PIL RGBA -> BGR
    return frame
def text_layer(fn):
    im = Image.new('RGBA', (W, H), (0, 0, 0, 0)); fn(ImageDraw.Draw(im)); return np.array(im)
_lbl = {}
def label(frame, txt):
    if txt not in _lbl:
        _lbl[txt] = text_layer(lambda d: plate_lines(d, [txt], 24, (W - 70 - ImageDraw.Draw(Image.new('L', (1, 1))).textlength(txt, font=font(24, False)), H - 84), 'left', pad=(8, 5), bold=False))
    return rgba_over(frame, _lbl[txt])

def overlay(frame, t):
    """documentary inserts replace / cover the talking head; returns (frame, captions_allowed)"""
    for t0, t1, kind, o in OV:
        if not (t0 <= t < t1): continue
        prog = (t - t0) / max(t1 - t0, 1e-3)
        fade = min(1.0, (t - t0) / 0.18, (t1 - t) / 0.18)          # short dip, never a hard flash
        if kind in ('broll', 'title') and o.get('img'):
            pic = picture_frame(o['img'], prog, full=o.get('full', False))
            if kind == 'title':
                txt = o['text']; n = int(len(txt) * min(1.0, (t - t0 - 0.35) / max(o.get('type', 1.3), 0.1))) if t - t0 > 0.35 else 0
                pic = (pic * 0.55).astype(np.uint8)
                lines = wrap(txt[:n], 76, 1500) if n else []
                cur = '' if n >= len(txt) and int(t * 2) % 2 else '▌'
                if lines: lines[-1] += cur
                elif cur: lines = [cur]
                lay = text_layer(lambda d: plate_lines(d, lines, 76, (W / 2, H / 2 - 60), 'center', pad=(18, 10)))
                pic = rgba_over(pic, lay)
            if o.get('label'): pic = label(pic, o['label'])
            frame = cv2.addWeighted(frame, 1 - fade, pic, fade, 0) if fade < 1 else pic
            return frame, kind != 'title'
        if kind == 'card':
            bg = np.zeros((H, W, 3), np.uint8)
            shown = ' '.join(w for ts_, w in o['ws'] if ts_ <= t)
            q = '«' + shown + ('»' if len(shown.split()) == len(o['ws']) else '')
            lines = wrap(q, 52, 1400)
            nl = len(wrap('«' + ' '.join(w for _, w in o['ws']) + '»', 52, 1400))
            ytop = H / 2 - nl * 92 / 2 - 30
            def dr(d):
                y = plate_lines(d, lines, 52, (W / 2, ytop), 'center', pad=(14, 8), gap=14)
                if o.get('source'): plate_lines(d, [o['source']], 26, (W / 2, ytop + nl * 92 + 50), 'center', pad=(10, 6), bold=False)
            bg = rgba_over(bg, text_layer(dr))
            frame = cv2.addWeighted(frame, 1 - fade, bg, fade, 0) if fade < 1 else bg
            return frame, False
    return frame, True

# ---------------- captions (drawn per frame: word-by-word growing plates) ----------------
CAP = C.get('cap', {})
CS, CML, CMV, CMAX = CAP.get('size', 50), CAP.get('margin_l', 110), CAP.get('margin_v', 120), CAP.get('max_chars', 30)
BIG = [b.lower().split() for b in CAP.get('big', [])]
PROCLITIC = set('в во к ко на с со у о об обо по за из от до для без под над при про через и а но или да не ни вот когда что чтобы если'.split())
ENCLITIC = {'же', 'ли', 'бы', 'б', 'ж'}
cw = [dict(w, o=src2out(w['s']), oe=src2out(w['e'])) for w in words]
# big phrases: their words become one group of their own
bigset = set()
for ph in BIG:
    for i in range(len(cw) - len(ph) + 1):
        if all(cw[i + j]['t'].startswith(ph[j][:max(3, len(ph[j]) - 2)]) for j in range(len(ph))):
            bigset.update(range(i, i + len(ph))); break
groups, cur = [], []
for i, w in enumerate(cw):
    gap = w['s'] - cw[i - 1]['e'] if i else 0          # source gap: a removed pause also ends a caption
    ln = len(' '.join(x['t'] for x in cur + [w]))
    prev = cw[i - 1]['w'].strip() if i else ''
    sent_end = prev[-1:] in '.?!…' and bool(prev)       # never run a caption across a sentence end
    comma = prev[-1:] in ',;:—' and len(' '.join(x['t'] for x in cur)) >= 12
    brk = bool(cur) and (ln > CMAX or gap > 0.5 or len(cur) >= 7 or sent_end or comma or ((i in bigset) != (i - 1 in bigset)))
    if brk and w['t'] in ENCLITIC and ln <= CMAX + 4 and gap < 0.5 and not sent_end: brk = False
    if brk:
        carry = []
        while len(cur) > 1 and cur[-1]['t'] in PROCLITIC and gap < 0.6 and not sent_end and not comma and (i in bigset) == (i - 1 in bigset):
            carry.insert(0, cur.pop())
        groups.append((cur, (i - 1) in bigset)); cur = carry
    cur.append(w)
if cur: groups.append((cur, (len(cw) - 1) in bigset))
# a lone last word («делами», «задачами») takes its neighbour along: «своими делами», «этими задачами»
for gi in range(1, len(groups)):
    g, big = groups[gi]; pg, pbig = groups[gi - 1]
    if len(g) != 1 or big or pbig or not pg or pg[-1]['w'].strip()[-1:] in '.?!…,': continue
    if len(' '.join(x['t'] for x in pg + g)) <= CMAX + 6: groups[gi - 1] = ([], pbig); groups[gi] = (pg + g, big)
    elif len(pg) >= 3: groups[gi - 1] = (pg[:-1], pbig); groups[gi] = ([pg[-1]] + g, big)
groups = [x for x in groups if x[0]]
CAPS = []   # (t0, t1, [(t_word, text)], big)
for gi, (g, big) in enumerate(groups):
    a = g[0]['o']; b = g[-1]['oe'] + 0.35
    if gi + 1 < len(groups): b = min(b + 0.4, groups[gi + 1][0][0]['o']) if groups[gi + 1][0][0]['o'] - b < 0.5 else b
    CAPS.append((a, min(b, TOTAL), [(x['o'], x['t']) for x in g], big))
_capcache = {}
CAP_MODE = CAP.get('mode', 'all')   # 'all' = every word (first long video) | 'none' = only kinetic moments
sys.path.insert(0, HERE)
from kinetic import Kinetic, Panel, set_theme
set_theme(C.get('theme', 'default'))
def _room(it):
    """free width beside the speaker AND his chair (the matte cuts them out together) in the block's band, over the
    WHOLE phrase (start / middle / end: he moves, the framing punches in) -> a big word never hides behind him"""
    from kinetic import Matte
    global _MATTE
    if '_MATTE' not in globals(): _MATTE = Matte()
    ts_ = np.linspace(it['from'], it['to'] + 0.5, 4)
    union = None
    for t_ in ts_:
        seg = next((p for p in plan if p[0] - 0.01 <= t_ <= p[1] + 0.01), None)
        if seg is None: continue
        z, (cx, cy, fw) = seg[2], seg[3]
        x, y, w_, h_ = box(z, cx, cy, fw)
        o = subprocess.run(['ffmpeg', '-v', 'error', '-ss', f"{t_:.2f}", '-i', SRC, '-frames:v', '1', '-f', 'rawvideo',
                            '-pix_fmt', 'bgr24', '-'], capture_output=True).stdout
        if len(o) != W * H * 3: continue
        fr = np.frombuffer(o, np.uint8).reshape(H, W, 3)
        M = np.float32([[W / w_, 0, -x * W / w_], [0, H / h_, -y * H / h_]])
        _MATTE.prev = None
        m = _MATTE(cv2.warpAffine(fr, M, (W, H))) > 0.25
        union = m if union is None else (union | m)
    m = cv2.dilate(union.astype(np.uint8), np.ones((1, 41), np.uint8)) > 0     # + drift / small moves
    mg = it.get('margin', 120); best = None
    for yc in ([it['y']] if 'y' in it else [0.42, 0.32, 0.24]):
        band = m[int(max(0, yc * H - 170)):int(min(H, yc * H + 170))]
        cols = np.where(band.sum(0) > 4)[0]
        if len(cols) == 0: room = 780
        elif it.get('side', 'left') == 'right': room = W - mg - cols.max() - 24
        else: room = cols.min() - mg - 24
        if best is None or room > best[0] + 60: best = (room, yc)
        if room >= 600: best = (room, yc); break
    it['y'] = best[1] if 'y' not in it or it.get('_auto_y') else it['y']
    return int(min(780, max(300, best[0])))
for it in C.get('kinetic', []):
    if it.get('side', 'auto') == 'auto':          # pick the side with more room beside him
        r = {}
        for sd in ('left', 'right'):
            t_ = dict(it, side=sd); r[sd] = (_room(t_), t_['y'])
        sd = max(r, key=lambda k: r[k][0]); it['side'], it['maxw'], it['y'] = sd, r[sd][0], r[sd][1]
    else:
        it.setdefault('maxw', _room(it))
KIN = Kinetic(C.get('kinetic', []), words, src2out, W, H) if C.get('kinetic') else None
PAN = Panel(C.get('panels', []), anchor_out, W, H) if C.get('panels') else None

def _track_head(it):
    """per-frame head position over the item's window (YuNet on every frame, gaps interpolated, zero-lag Gaussian
    smoothing inside each piece; never smoothed across a cut) -> offsets relative to the first frame"""
    from skin import yunet_detect
    from scipy.ndimage import gaussian_filter1d
    t0, t1 = it['t0'], it['t1'] + 0.3
    acc, xs, ys = 0.0, [], []
    for s_, e_, z_, _f in plan:
        a, b = acc, acc + (e_ - s_); acc = b
        lo, hi = max(a, t0), min(b, t1)
        if hi <= lo: continue
        n = int(round(hi * FPS)) - int(round(lo * FPS))
        if n <= 0: continue
        o = subprocess.run(['ffmpeg', '-v', 'error', '-ss', f'{s_ + lo - a:.3f}', '-i', SRC, '-frames:v', str(n), '-vf', 'scale=960:540',
                            '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'], capture_output=True).stdout
        fr = np.frombuffer(o, np.uint8).reshape(-1, 540, 960, 3)
        px, py = [], []
        prev = None
        for f_ in fr:
            bb, _lm = yunet_detect(np.ascontiguousarray(f_))
            # only HIS face: big enough and no jump (another shot / another person / a false hit) -> else hold
            ok = bb is not None and bb[2] * 2 > 0.06 * W
            if ok:
                c_ = ((bb[0] + bb[2] / 2) * 2, (bb[1] + bb[3] * 0.45) * 2)
                if prev is not None and np.hypot(c_[0] - prev[0], c_[1] - prev[1]) > 0.08 * W: ok = False
            if not ok: px.append(np.nan); py.append(np.nan)
            else: px.append(c_[0]); py.append(c_[1]); prev = c_
        px, py = np.array(px, float), np.array(py, float)
        for arr in (px, py):
            ok = ~np.isnan(arr)
            if ok.sum() == 0: arr[:] = np.nan; continue
            arr[~ok] = np.interp(np.where(~ok)[0], np.where(ok)[0], arr[ok])
            arr[:] = gaussian_filter1d(arr, it.get('track_smooth', 4.0), mode='nearest')
        xs.append(px); ys.append(py)
    X, Y = np.concatenate(xs), np.concatenate(ys)
    if np.isnan(X).all(): return None
    for arr in (X, Y):
        ok = ~np.isnan(arr); arr[~ok] = np.interp(np.where(~ok)[0], np.where(ok)[0], arr[ok])
    return (int(round(t0 * FPS)) / FPS, FPS, X - X[0], Y - Y[0])
if KIN is not None:
    for it in KIN.items:
        if it.get('track'):
            _cf = f'{wd}/{VID}.tracks.json'
            _cache = json.load(open(_cf)) if os.path.exists(_cf) else {}
            _key = f"{it['t0']:.3f}-{it['t1']:.3f}-{it.get('track_smooth', 4.0)}"
            if _key in _cache: tr_ = (_cache[_key][0], FPS, np.array(_cache[_key][1]), np.array(_cache[_key][2]))
            else:
                tr_ = _track_head(it)
                if tr_ is not None:
                    _cache[_key] = [tr_[0], tr_[2].tolist(), tr_[3].tolist()]; json.dump(_cache, open(_cf, 'w'))
            if tr_ is not None:
                KIN.tracks[id(it)] = tr_
                print(f"  track {it['t0']:.2f}: head moves x {tr_[2].min():.0f}..{tr_[2].max():.0f}, y {tr_[3].min():.0f}..{tr_[3].max():.0f}")
from kinetic import Label, Subs, Typer
def _out_ranges(rs): return [(src2out(a), src2out(b)) for a, b in rs]
# scene changes (source cut list) -> every block is GONE before the picture changes (owner, Dec 15 2026)
CUTS = []
if C.get('scene_cuts'):
    for x in (float(v) for v in open(C['scene_cuts'])):
        if any(s_ + 0.02 < x < e_ - 0.02 for s_, e_ in keeps): CUTS.append(src2out(x))
    for s_, e_ in keeps[1:]: pass
def _next_cut(t): return next((c_ for c_ in CUTS if c_ > t + 0.05), 1e9)
def _prev_cut(t): return max((c_ for c_ in CUTS if c_ <= t), default=-1e9)
if CUTS and KIN is not None:
    for it in KIN.items:
        nc = _next_cut(it['t0'])
        if it['t1'] + 0.25 > nc - 0.03:
            it['t1'] = nc - 0.28
            print(f"  KIN {it['t0']:.2f}: ends before the cut at {nc:.2f}")
if CUTS and PAN is not None:
    keep_ = []
    for p_ in PAN.items:
        pc = _next_cut(p_['t0'] - 0.06)
        if pc - p_['t0'] < 0.6: p_['t0'] = pc + 0.05            # starts right before a cut -> start in the new scene
        nc = _next_cut(p_['t0'])
        if p_['t1'] > nc - 0.02: p_['t1'] = nc - 0.02
        if p_['t1'] - p_['t0'] >= 1.5: keep_.append(p_)
        else: print(f"  PANEL {p_.get('title')} dropped: no room between cuts")
    PAN.items = keep_
TY = None
if C.get('typer'):
    _items = []
    for a_, b_, text in json.load(open(C['typer']['text'])):
        wt = [src2out(w['s']) for w in ALL if a_ - 0.05 <= w['s'] <= b_]
        _items.append((src2out(a_), src2out(b_), text, wt))
    TY = Typer(_items, _out_ranges(C['typer']['ranges']), W, H, size=C['typer'].get('size', 36))
# clean bottom subtitles only on the on-location footage (owner, Dec 15 2026)
SUBR = _out_ranges(C.get('subs', {}).get('ranges', []))
SUBS = Subs([(a, b, ws) for a, b, ws, big in CAPS if any(x - 0.05 <= (a + b) / 2 < y for x, y in SUBR)], W, H,
            size=C.get('subs', {}).get('size', 54)) if SUBR else None
LAB = Label([dict(l, **{'from': src2out(l['from']), 'to': src2out(l['to'])}) for l in C.get('labels', [])], W, H) if C.get('labels') else None
def caption(frame, t):
    if KIN is not None: frame = KIN(frame, t)          # kinetic words go BEHIND the speaker, panels on top
    if PAN is not None: frame = PAN(frame, t)
    if SUBS is not None: frame = SUBS(frame, t)
    if TY is not None: frame = TY(frame, t)
    if LAB is not None: frame = LAB(frame, t)
    if CAP_MODE == 'none' or (KIN is not None and KIN.active(t)): return frame
    if any(a <= t < b for a, b in NOCAP): return frame
    for a, b, ws, big in CAPS:
        if a <= t < b:
            n = sum(1 for tw, _ in ws if tw <= t + 0.02) or 1
            key = (a, n)
            if key not in _capcache:
                txt = ' '.join(x for _, x in ws[:n])
                if big:
                    _capcache[key] = text_layer(lambda d: plate_lines(d, [txt], int(CS * 1.75), (W / 2, H - CMV - 150), 'center', pad=(20, 12)))
                else:
                    _capcache[key] = text_layer(lambda d: plate_lines(d, [txt], CS, (CML, H - CMV - CS), 'left', pad=(14, 8)))
                if len(_capcache) > 400: _capcache.pop(next(iter(_capcache)))
            return rgba_over(frame, _capcache[key])
    return frame

# ---------------- audio ----------------
def chan_db(c):
    o = subprocess.run(['ffmpeg', '-v', 'info', '-i', SRC, '-af', f'pan=mono|c0={c},volumedetect', '-f', 'null', '-'],
                       capture_output=True, text=True).stderr
    m = re.search(r'mean_volume: ([-\d.]+)', o); return float(m.group(1)) if m else -99.0
def build_audio(path):
    l, r = chan_db('FL'), chan_db('FR')
    mono = 'pan=mono|c0=FL' if l - r > 12 else 'pan=mono|c0=FR' if r - l > 12 else 'pan=mono|c0=0.5*FL+0.5*FR'
    V = C.get('voice', {})
    chain = ['highpass=f=80']
    if V.get('denoise', 8): chain.append(f"afftdn=nr={V.get('denoise', 8)}:nf=-42:tn=1")
    if V.get('comp', True):
        chain += ['acompressor=threshold=-24dB:ratio=3:attack=6:release=140:knee=4:makeup=4', 'deesser=i=0.35:f=0.55']
    # level every SENTENCE to the same loudness before the compressor (owner, Dec 15 2026: «звук везде должен
    # звучать одинаково» — phone selfies −14, studio lav −19…−25 LUFS). Gaps without speech keep their own level.
    lv = C.get('level')
    segs = []
    if lv:
        tgt = lv.get('target', -18.0); mx = lv.get('max_gain', 10.0)
        for seg in tr:
            a_, b_ = seg['words'][0]['s'], seg['words'][-1]['e']
            if b_ - a_ < 0.4: continue
            o = subprocess.run(['ffmpeg', '-hide_banner', '-ss', f'{a_:.2f}', '-t', f'{b_ - a_:.2f}', '-i', SRC, '-af', f'{mono},ebur128',
                                '-f', 'null', '-'], capture_output=True, text=True).stderr
            m = re.findall(r'I:\s+(-?[\d.]+) LUFS', o)
            if m and float(m[-1]) > -60: segs.append((a_, b_, max(-mx, min(mx, tgt - float(m[-1])))))
        json.dump(segs, open(f'{wd}/{VID}.levels.json', 'w'))
    def gain_at(t):
        for a_, b_, g_ in segs:
            if a_ - 0.6 <= t <= b_ + 0.8: return g_      # short pauses take the sentence's gain (no pumping)
        return 0.0
    fl, lab = [], []
    k = 0
    for i, (s, e, z, _) in enumerate(plan):
        # split the piece where the sentence (= gain) changes; fades only on real cut edges
        cuts = sorted({s, e} | {x for a_, b_, _g in segs for x in (a_ - 0.6, b_ + 0.8) if s < x < e})
        for j, (u, v) in enumerate(zip(cuts, cuts[1:])):
            if v - u < 0.01: continue
            d = v - u; fa = min(0.015, d / 4); g = gain_at((u + v) / 2)
            fin = f",afade=t=in:d={fa:.3f}" if j == 0 else ''
            fout = f",afade=t=out:st={d - fa:.3f}:d={fa:.3f}" if v == e else ''
            fl.append(f"[0:a]{mono},atrim={u:.3f}:{v:.3f},asetpts=PTS-STARTPTS,volume={g:.2f}dB{fin}{fout}[a{k}]")
            lab.append(f'[a{k}]'); k += 1
    fl.append(f"{''.join(lab)}concat=n={len(lab)}:v=0:a=1,{','.join(chain)},afade=t=out:st={max(0, TOTAL - 0.4):.3f}:d=0.4,"
              f"loudnorm=I=-14:TP=-1.5:LRA=9,aresample=48000[v]")
    inputs = ['-i', SRC]; last = '[v]'
    clicks = [] if C.get('click_db') is None else [t for t0, t1, k, o in OV if k == 'card' for t, _ in o['ws']] + \
             [t0 + 0.35 + j * 0.09 for t0, t1, k, o in OV if k == 'title' for j in range(0, len(o['text']), 2) if j * 0.09 * 2 < o.get('type', 1.3) * 2]
    if clicks:
        inputs += ['-i', f'{HERE}/../assets/sfx/click.wav']
        sp = len(clicks)
        fl.append(f"[1:a]aformat=channel_layouts=mono,volume={C['click_db']}dB,asplit={sp}" + ''.join(f'[c{j}]' for j in range(sp)))
        for j, t in enumerate(clicks): fl.append(f"[c{j}]adelay={int(t * 1000)}|{int(t * 1000)}[d{j}]")
        fl.append(f"{last}{''.join(f'[d{j}]' for j in range(sp))}amix=inputs={sp + 1}:duration=first:normalize=0[vc]"); last = '[vc]'
    M = C.get('music')
    if M:
        inputs += ['-stream_loop', '-1', '-i', M['file']]; mi = len([x for x in inputs if x == '-i']) - 1
        fl.append(f"[{mi}:a]aformat=channel_layouts=stereo,volume={M.get('volume_db', -30)}dB,afade=t=out:st={max(0, TOTAL - 2):.3f}:d=2[mu]")
        fl.append(f"{last}asplit=2[vx][sc];[mu][sc]sidechaincompress=threshold=0.03:ratio=4:attack=20:release=400[md];"
                  f"[vx]pan=stereo|c0=c0|c1=c0[vs];[vs][md]amix=inputs=2:duration=first:normalize=0[mx]")
    else:
        fl.append(f"{last}pan=stereo|c0=c0|c1=c0[mx]")
    fl.append("[mx]loudnorm=I=-14:TP=-1.5:LRA=11,aresample=48000[out]")   # final −14 LUFS on the whole mix
    fg = f'{wd}/{VID}.afilter'; open(fg, 'w').write(';\n'.join(fl))
    subprocess.run(['ffmpeg', '-v', 'error', '-y', *inputs, '-filter_complex_script', fg, '-map', '[out]', '-t', f'{TOTAL:.3f}',
                    '-c:a', 'pcm_s16le', '-ar', '48000', path], check=True)

# ---------------- render ----------------
CP = None
# sensitive picture inside his edit (owner, Dec 15 2026: photo of the bodies) -> light blur + a «prohibited» sign
BB = C.get('blur_boxes', [])
_ban = {}
def _ban_icon(d):
    if d not in _ban:
        from PIL import Image, ImageDraw, ImageFilter
        S = 4; R = d * S // 2; im = Image.new('RGBA', (d * S + 40 * S, d * S + 40 * S), (0, 0, 0, 0))
        dr = ImageDraw.Draw(im); c = im.width // 2; th = max(6, d // 9) * S
        sh = Image.new('RGBA', im.size, (0, 0, 0, 0)); ds = ImageDraw.Draw(sh)
        ds.ellipse([c - R, c - R + 6 * S, c + R, c + R + 6 * S], outline=(0, 0, 0, 150), width=th)
        sh = sh.filter(ImageFilter.GaussianBlur(8 * S))
        dr.ellipse([c - R, c - R, c + R, c + R], fill=(0, 0, 0, 70), outline=(196, 36, 40, 255), width=th)
        import math
        k_ = (R - th / 2) / math.sqrt(2)
        dr.line([c - k_, c - k_, c + k_, c + k_], fill=(196, 36, 40, 255), width=th)
        sh.alpha_composite(im)
        _ban[d] = np.array(sh.resize((im.width // S, im.height // S), Image.LANCZOS))
    return _ban[d]
def blur_boxes(fr, t_src):
    for b in BB:
        if not (b['from'] <= t_src <= b['to']): continue
        x, y, w, h = b['box']
        fr = fr.copy()
        fr[y:y + h, x:x + w] = cv2.GaussianBlur(fr[y:y + h, x:x + w], (0, 0), b.get('sigma', 5))
        if b.get('icon', 'ban') == 'ban':
            ic = _ban_icon(int(min(w, h) * b.get('icon_size', 0.5)))
            ih, iw = ic.shape[:2]; ox, oy = x + (w - iw) // 2, y + (h - ih) // 2
            a = ic[:, :, 3:4].astype(np.float32) / 255
            roi = fr[oy:oy + ih, ox:ox + iw].astype(np.float32)
            fr[oy:oy + ih, ox:ox + iw] = (roi * (1 - a) + ic[:, :, 2::-1].astype(np.float32) * a).astype(np.uint8)
    return fr
if C.get('cleanplate'):
    from cleanplate import CleanPlate
    CP = CleanPlate(C['cleanplate']['dir'], C['cleanplate']['ranges'])

def render(a=0.0, b=None):
    b = TOTAL if b is None else min(b, TOTAL)
    wav = f'{wd}/{VID}.wav'
    if not ('--keep-audio' in sys.argv and os.path.exists(wav)): build_audio(wav)   # previews: reuse the sound
    out = f"{od}/{VID}{'' if (a, b) == (0.0, TOTAL) else f'_preview_{a:.0f}_{b:.0f}'}.mp4"
    enc = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
        '-ss', f'{a:.3f}', '-i', wav, '-map', '0:v', '-map', '1:a', '-vf', 'scale=out_color_matrix=bt709:out_range=tv',
        '-c:v', 'libx264', '-preset', 'slow', '-crf', str(C.get('crf', 17)), '-pix_fmt', 'yuv420p', '-profile:v', 'high',
        '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-color_range', 'tv',
        '-maxrate', '25M', '-bufsize', '50M', '-c:a', 'aac', '-b:a', '256k', '-movflags', '+faststart', '-shortest', out], stdin=subprocess.PIPE)
    acc, written = 0.0, round(a * FPS)
    fsz = W * H * 3
    for s, e, z, (cx, cy, fw) in plan:
        seg0, acc = acc, acc + (e - s)
        if acc <= a or seg0 >= b: continue
        o0 = max(a, seg0); o1 = min(b, acc)
        n = round(o1 * FPS) - written
        if n <= 0: continue
        ss = s + (o0 - seg0)
        rd = subprocess.Popen(['ffmpeg', '-v', 'error', '-ss', f'{ss:.3f}', '-i', SRC, '-an', '-frames:v', str(n),
            '-vf', 'scale=in_color_matrix=bt709:in_range=tv', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'], stdout=subprocess.PIPE)
        segn = max(1, round((e - s) * FPS)); k0 = round((o0 - seg0) * FPS)
        last = None
        for k in range(n):
            buf = rd.stdout.read(fsz)
            if len(buf) == fsz:
                last = np.frombuffer(buf, np.uint8).reshape(H, W, 3)
                if CP is not None: last = CP(last, ss + k / FPS)     # dusty desk -> clean plate
                if BB: last = blur_boxes(last, ss + k / FPS)
            if last is None: continue
            zz = z * (1 + DRIFT * (k0 + k) / segn)
            x, y, w_, h_ = box(zz, cx, cy, fw)
            M = np.float32([[W / w_, 0, -x * W / w_], [0, H / h_, -y * H / h_]])
            fr = cv2.warpAffine(last, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT) if zz > 1.0005 else last.copy()
            t = written / FPS
            fr, capok = overlay(fr, t)
            if capok: fr = caption(fr, t)
            enc.stdin.write(np.ascontiguousarray(fr).tobytes()); written += 1
        rd.stdout.close(); rd.wait()
    enc.stdin.close(); enc.wait()
    return out

print(f"{VID}: {len(keeps)} pieces, source {sum(b - a for a, b in parts):.1f}s -> {TOTAL:.1f}s; "
      f"{len(OV)} inserts, {len(CAPS)} captions")
if CAP_MODE != 'none':
    for a_, b_, ws, big in CAPS: print(f"  {a_:6.2f}-{b_:6.2f} {'BIG ' if big else ''}{' '.join(x for _, x in ws)}")
for it in (KIN.items if KIN else []):
    print(f"  KIN {it['t0']:6.2f}-{it['t1']:6.2f} {it['side']:5} w{it['maxw']} y{it['y']} " + ' / '.join(' '.join(('*' if x['big'] else '') + x['t'] for x in ln) for ln in it['lines']))
for p_ in (PAN.items if PAN else []): print(f"  PANEL {p_['t0']:6.2f}-{p_['t1']:6.2f} {p_.get('title')}")
if '--audio' in sys.argv:
    build_audio(f'{wd}/{VID}.wav'); print('->', f'{wd}/{VID}.wav'); sys.exit()
if '--dry' not in sys.argv:
    pa, pb = 0.0, None
    if '--preview' in sys.argv:
        pa, pb = map(float, sys.argv[sys.argv.index('--preview') + 1].split(':'))
    print('->', render(pa, pb))
