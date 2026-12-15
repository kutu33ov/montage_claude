"""Kinetic captions + info panels for long 16:9 videos (owner, Dec 14 2026):
«субтитры только в важных местах … сзади меня, слева справа, эффектно вылетали, одно слово больше другое
маленькое, хочу динамику» and «вставки не часто, как на этой фотке» (dark glass panel: red-dot label, big title,
numbered rows with red pills, red footer with a progress line).

Kinetic(cfg_list, words, src2out, W, H) — each item:
  {"from": src_t, "to": src_t, "side": "left"|"right", "big": ["слово", ...], "behind": true,
   "y": 0.42 (block centre, fraction of H), "accent": ["слово"] (red), "hold": 0.5}
  The words spoken in [from, to] fly in one by one exactly when spoken; big words are huge (own line),
  the rest small (share a line). behind=true -> the speaker (MODNet matte) is pasted back over the text.
Panel(cfg_list, anchor_fn, W, H) — each item:
  {"word"/"at"/"out", "dur": 6, "side": "left", "label": "план на сегодня", "title": "монтируем",
   "rows": [{"text": "черновая нарезка", "tag": "claude", "word"/"at"/"out": optional reveal}], "footer": "делает нейросеть"}
"""
import os, re
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
F_BLACK = os.path.join(ROOT, 'assets/fonts/Inter-Black.otf')
F_XB = os.path.join(ROOT, 'assets/fonts/Inter-ExtraBold.otf')
F_SB = os.path.join(ROOT, 'assets/fonts/Inter-SemiBold.otf')
RED = (235, 51, 64)
F_SERIF = '/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf'
# colour / font theme. 'default' = white + red (long2). 'noir' (owner, Dec 15 2026: «в более сером стиле нуарном»):
# grey tones, classic serif for the big words (old film title cards), light accent instead of red, film grain on text.
TH = dict(text=(255, 255, 255), small=(255, 255, 255), accent=RED, pill=RED, dot=RED, footer=RED, title=(255, 255, 255),
          big_font=F_BLACK, small_font=F_XB, sub=(255, 255, 255), sub_new=RED, grain=0, glow=0, shadow=0.45, edge=0)
def set_theme(name):
    if name == 'noir':
        # (Dec 15: «текст сливается с фоном» on grey sky / snow -> lighter greys + dense dark shadow + tight dark edge)
        TH.update(text=(232, 232, 228), small=(212, 212, 208), accent=(255, 255, 252), pill=(70, 70, 74), dot=(205, 205, 205),
                  footer=(185, 185, 182), title=(232, 232, 228), big_font=F_SERIF, small_font=F_SB, sub=(225, 225, 221),
                  sub_new=(255, 255, 255), grain=16, glow=1, shadow=0.9, edge=1)
_fc = {}
def font(p, s):
    if (p, s) not in _fc: _fc[(p, s)] = ImageFont.truetype(p, s)
    return _fc[(p, s)]
def ease_out(x): x = min(max(x, 0.0), 1.0); return 1 - (1 - x) ** 3
def ease_back(x, k=1.6):   # slight overshoot: the word «lands»
    x = min(max(x, 0.0), 1.0) - 1; return 1 + (k + 1) * x ** 3 + k * x ** 2

def over(frame, rgba, x0=0, y0=0):
    """alpha-blend an RGBA (PIL order) numpy array onto a BGR frame at (x0, y0), clipped"""
    h, w = rgba.shape[:2]; H, W = frame.shape[:2]
    xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + w, W), min(y0 + h, H)
    if xa >= xb or ya >= yb: return frame
    s = rgba[ya - y0:yb - y0, xa - x0:xb - x0]
    a = s[:, :, 3:4].astype(np.float32) / 255
    roi = frame[ya:yb, xa:xb].astype(np.float32)
    frame[ya:yb, xa:xb] = (roi * (1 - a) + s[:, :, 2::-1].astype(np.float32) * a).astype(np.uint8)
    return frame

class Matte:
    def __init__(self):
        import onnxruntime as ort
        so = ort.SessionOptions(); so.intra_op_num_threads = 4
        self.s = ort.InferenceSession(os.path.join(ROOT, 'models/modnet/onnx/model.onnx'), so, providers=['CPUExecutionProvider'])
        self.prev = None
    def __call__(self, bgr):
        h, w = bgr.shape[:2]; mw = 512; mh = int(round(512 * h / w / 32)) * 32
        x = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (mw, mh), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        m = self.s.run(None, {self.s.get_inputs()[0].name: ((x - 0.5) / 0.5).transpose(2, 0, 1)[None]})[0][0, 0]
        # no temporal blending: it made the cut-out edge trail one frame behind his head («лагает»)
        self.prev = m
        m = cv2.GaussianBlur(m, (0, 0), 0.8)
        return np.clip(cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR), 0, 1)

class Kinetic:
    BIG, SMALL = 190, 58
    def __init__(self, items, words, src2out, W, H):
        self.W, self.H, self.items, self.matte = W, H, [], None
        for it in items:
            ws = [w for w in words if it['from'] - 0.05 <= w['s'] <= it['to']]
            if not ws: continue
            big = [b.lower() for b in it.get('big', [])]; acc = [a.lower() for a in it.get('accent', [])]
            toks = []
            for w in ws:
                t = re.sub(r'[.,!?…«»"]', '', w['w'].strip()).upper()
                lw = t.lower()
                isbig = any(lw.startswith(b[:max(3, len(b) - 2)]) for b in big)
                toks.append(dict(t=t, o=src2out(w['s']), big=isbig, red=any(lw.startswith(a[:max(3, len(a) - 2)]) for a in acc)))
            lines, cur = [], []
            for tk in toks:                       # big word = own line; small words share a line (≤ 16 chars)
                if tk['big']:
                    if cur: lines.append(cur); cur = []
                    lines.append([tk])
                else:
                    if cur and len(' '.join(x['t'] for x in cur + [tk])) > 16: lines.append(cur); cur = []
                    cur.append(tk)
            if cur: lines.append(cur)
            t0 = toks[0]['o'] - 0.05; t1 = src2out(ws[-1]['e']) + it.get('hold', 0.6)
            self.items.append(dict(it, lines=lines, t0=t0, t1=t1, side=it.get('side', 'left')))
        if any(i.get('behind', True) for i in self.items): self.matte = Matte()
        self._layout = {}
        self.tracks = {}      # id(item) -> (t_first_frame, fps, dx[], dy[]): text glued to the head (make_long fills it)

    def offset(self, it, t):
        tr = self.tracks.get(id(it))
        if tr is None: return 0.0, 0.0
        t0, fps, dx, dy = tr
        i = int(round((t - t0) * fps)); i = min(max(i, 0), len(dx) - 1)
        return float(dx[i]), float(dy[i])

    def active(self, t): return next((i for i in self.items if i['t0'] <= t < i['t1'] + 0.25), None)

    def layout(self, it):
        k = id(it)
        if k in self._layout: return self._layout[k]
        d = ImageDraw.Draw(Image.new('L', (1, 1)))
        rows, y = [], 0
        maxw = it.get("maxw", 720)      # the block stays beside the head (words hidden behind the face are unreadable)
        # big words: as large as fits; small words stay ≤ 40 % of the smallest big word (the size contrast IS the effect)
        bigs = []
        for ln in it['lines']:
            if ln[0]['big']:
                tw = d.textlength(' '.join(x['t'] for x in ln), font=font(TH['big_font'], self.BIG))
                bigs.append(int(self.BIG * min(1.0, maxw / tw)))
        small = min(self.SMALL, max(30, int(0.4 * min(bigs)))) if bigs else self.SMALL
        for ln in it['lines']:
            big = ln[0]['big']
            size = int(self.BIG * min(1.0, maxw / d.textlength(' '.join(x['t'] for x in ln), font=font(F_BLACK, self.BIG)))) if big else small
            f = font(TH['big_font'] if big else TH['small_font'], size)
            tw = d.textlength(' '.join(x['t'] for x in ln), font=f)
            if tw > maxw: size = int(size * maxw / tw); f = font(TH['big_font'] if big else TH['small_font'], size)
            asc, desc = f.getmetrics(); lh = int((asc + desc) * (0.86 if big else 1.0))
            xs, x = [], 0
            for tk in ln:
                xs.append(x); x += d.textlength(tk['t'], font=f) + (0 if big else d.textlength(' ', font=f) * 1.1)
            rows.append(dict(ln=ln, f=f, y=y, xs=xs, w=x, h=lh, big=big)); y += lh + (6 if big else 10)
        bw = max(r['w'] for r in rows); bh = y
        # the block must fit beside the speaker: shrink big words if too wide
        self._layout[k] = (rows, bw, bh); return self._layout[k]

    def __call__(self, frame, t):
        it = self.active(t)
        if it is None: return frame
        rows, bw, bh = self.layout(it)
        W, H = self.W, self.H
        margin = it.get('margin', 120)
        cy = it.get('y', 0.42) * H
        out_p = ease_out((t - it['t1']) / 0.25) if t > it['t1'] else 0.0      # exit: slide up + fade
        layer = Image.new('RGBA', (W, H), (0, 0, 0, 0)); d = ImageDraw.Draw(layer)
        shadow = Image.new('RGBA', (W, H), (0, 0, 0, 0)); ds = ImageDraw.Draw(shadow)
        tdx, tdy = self.offset(it, t)
        # keep the whole block inside the frame while it follows the head
        bx0 = margin if it['side'] == 'left' else W - margin - bw
        tdx = min(max(tdx, 24 - bx0), W - 24 - (bx0 + bw)); tdy = min(max(tdy, 24 - (cy - bh / 2)), H - 24 - (cy + bh / 2))
        y0 = cy - bh / 2 - 30 * out_p + tdy
        for r in rows:
            for tk, x in zip(r['ln'], r['xs']):
                p = (t - tk['o']) / (0.22 if r['big'] else 0.16)
                if p <= 0: continue
                sc = ease_back(p) if r['big'] else ease_out(p)
                a = int(255 * min(1.0, p * 1.8) * (1 - out_p))
                if a <= 0: continue
                tw = d.textlength(tk['t'], font=r['f'])
                if it['side'] == 'left': bx = margin + x + tdx
                else: bx = W - margin - r['w'] + x + tdx
                # fly in: big words drop from above with overshoot, small words slide sideways
                dx = 0 if r['big'] else (1 - sc) * (-60 if it['side'] == 'left' else 60)
                dy = (1 - sc) * (-70 if r['big'] else 0)
                col = TH['accent'] if tk['red'] else (TH['text'] if r['big'] else TH['small'])
                if r['big'] and p < 1:   # scale-in for big words (draw onto its own tile)
                    s = 0.6 + 0.4 * min(sc, 1.08)
                    tile = Image.new('RGBA', (int(tw) + 40, r['h'] + 60), (0, 0, 0, 0))
                    ImageDraw.Draw(tile).text((20, 10), tk['t'], font=r['f'], fill=col + (a,))
                    tile = tile.resize((max(1, int(tile.width * s)), max(1, int(tile.height * s))), Image.BICUBIC)
                    cx_, cy_ = bx + tw / 2, y0 + r['y'] + r['h'] / 2 + dy
                    layer.alpha_composite(tile, (int(cx_ - tile.width / 2), int(cy_ - tile.height / 2)))
                    ds.text((bx + dx, y0 + r['y'] + dy + 4), tk['t'], font=r['f'], fill=(0, 0, 0, int(a * min(1, TH['shadow'] * 0.8))))
                else:
                    d.text((bx + dx, y0 + r['y'] + dy), tk['t'], font=r['f'], fill=col + (a,))
                    ds.text((bx + dx, y0 + r['y'] + dy + 4), tk['t'], font=r['f'], fill=(0, 0, 0, int(a * TH['shadow'])))
        sh_tight = shadow.filter(ImageFilter.GaussianBlur(3)) if TH['edge'] else None
        shadow = shadow.filter(ImageFilter.GaussianBlur(12 if TH['edge'] else 10))
        if sh_tight is not None:      # dark edge right around the letters: readable on snow / grey sky
            shadow.alpha_composite(sh_tight); shadow.alpha_composite(sh_tight)
        if TH['glow']:   # noir: faint light bloom around the letters
            gl = layer.filter(ImageFilter.GaussianBlur(14)); ga = np.array(gl); ga[:, :, 3] = (ga[:, :, 3] * 0.35).astype(np.uint8)
            shadow.alpha_composite(Image.fromarray(ga))
        shadow.alpha_composite(layer)
        lay = np.array(shadow)
        if TH['grain']:  # film grain on the text only
            n = np.random.randint(0, TH['grain'], lay.shape[:2], dtype=np.int16)
            lay[:, :, :3] = np.clip(lay[:, :, :3].astype(np.int16) - n[:, :, None], 0, 255).astype(np.uint8)
        if it.get('behind', True) and self.matte is not None:
            m = self.matte(frame)
            m = np.clip((m - 0.3) / 0.25, 0, 1)    # hard edge: a letter is either behind him or fully visible (no ghost «П»)
            lay[:, :, 3] = (lay[:, :, 3].astype(np.float32) * (1 - m)).astype(np.uint8)   # speaker stays in front
        else:
            if self.matte is not None: self.matte.prev = None
        return over(frame, lay)

class Panel:
    def __init__(self, items, anchor, W, H):
        self.W, self.H = W, H; self.items = []
        for p in items:
            t0 = anchor(p); rows = []
            for i, r in enumerate(p.get('rows', [])):
                rt = t0 - 1 if r.get('static') else anchor(r) if any(k in r for k in ('word', 'at', 'out')) else t0 + 0.45 + 0.35 * i
                rows.append(dict(r, t=rt))
            self.items.append(dict(p, t0=t0, t1=t0 + p.get('dur', 6.0), rows=rows))
        self._bg = {}

    def card(self, p, t):
        W = p.get('w', 700); pad = 34
        label = p.get('label', '').upper(); title = p.get('title', '').upper(); footer = p.get('footer', '').upper()
        fl, ft, fr, fp, ff = font(F_SB, 22), font(TH['big_font'], 66), font(F_XB, 34), font(F_XB, 18), font(F_XB, 26)
        rh = 84; hh = pad + 34 + 80 + 10 + rh * len(p['rows']) + (70 if footer else 20)
        im = Image.new('RGBA', (W, hh), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
        y = pad
        if label:
            d.ellipse([pad, y + 8, pad + 10, y + 18], fill=TH['dot'] + (255,))
            d.text((pad + 22, y), label, font=fl, fill=(205, 205, 210, 255), spacing=2); y += 34
        if d.textlength(title, font=ft) > W - 2 * pad:      # long title: shrink to the card width
            ft = font(TH['big_font'], int(66 * (W - 2 * pad) / d.textlength(title, font=ft)))
        d.text((pad, y + (66 - ft.size) // 2), title, font=ft, fill=TH['title'] + (255,)); y += 90
        for i, r in enumerate(p['rows']):
            rp = ease_out((t - r['t']) / 0.3)
            if rp <= 0: y += rh; continue
            a = int(255 * rp); sx = int((1 - rp) * 40)
            d.line([pad, y, W - pad, y], fill=(255, 255, 255, int(40 * rp)), width=2)
            yc = y + rh // 2
            d.text((pad + sx, yc - 12), f'{i + 1:02d}', font=font(F_SB, 22), fill=(170, 170, 175, a))
            tg = r.get('tag', '').upper(); tw = (d.textlength(tg, font=fp) + 36) if tg else 0
            room = W - pad - 70 - pad - tw - 18                 # row text never runs into the red pill
            txt = r['text'].upper(); f_ = fr
            if d.textlength(txt, font=f_) > room: f_ = font(F_XB, max(18, int(34 * room / d.textlength(txt, font=fr))))
            d.text((pad + 70 + sx, yc - f_.size * 0.62), txt, font=f_, fill=(255, 255, 255, a))
            if tg:
                x1 = W - pad; x0 = x1 - tw
                d.rounded_rectangle([x0, yc - 19, x1, yc + 19], radius=19, fill=TH['pill'] + (a,))
                d.text((x0 + 18, yc - 11), tg, font=fp, fill=(255, 255, 255, a))
            y += rh
        d.line([pad, y, W - pad, y], fill=(255, 255, 255, 40), width=2)
        if footer:
            y += 26; d.text((pad, y), footer, font=ff, fill=TH['footer'] + (255,))
            fw = d.textlength(footer, font=ff) + 18
            prog = ease_out((t - p['t0'] - 0.6) / max(p['t1'] - p['t0'] - 1.2, 0.5))
            d.line([pad + fw, y + 16, pad + fw + 160, y + 16], fill=(255, 255, 255, 50), width=4)
            d.line([pad + fw, y + 16, pad + fw + 160 * prog, y + 16], fill=TH['footer'] + (255,), width=4)
        return im

    def __call__(self, frame, t):
        p = next((p for p in self.items if p['t0'] <= t < p['t1']), None)
        if p is None: return frame
        ip = ease_out((t - p['t0']) / 0.35); op = ease_out((t - (p['t1'] - 0.3)) / 0.3) if t > p['t1'] - 0.3 else 0
        vis = ip * (1 - op)
        if vis <= 0.01: return frame
        card = self.card(p, t)
        cw, ch = card.size
        x = p.get('x', 110 if p.get('side', 'left') == 'left' else self.W - 110 - cw)
        y = p.get('y', 130) + int((1 - ip) * 30)
        x += int((1 - ip) * (-50 if p.get('side', 'left') == 'left' else 50))
        # frosted dark glass under the card
        x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + cw, self.W), min(y + ch, self.H)
        roi = frame[y0:y1, x0:x1]
        glass = cv2.GaussianBlur(roi, (0, 0), 18)
        glass = (glass.astype(np.float32) * 0.32 + np.array([18, 16, 16], np.float32) * 0.68).astype(np.uint8)
        mask = Image.new('L', (cw, ch), 0); ImageDraw.Draw(mask).rounded_rectangle([0, 0, cw - 1, ch - 1], radius=26, fill=255)
        m = (np.array(mask)[y0 - y:y1 - y, x0 - x:x1 - x].astype(np.float32) / 255 * vis)[:, :, None]
        frame[y0:y1, x0:x1] = (roi * (1 - m) + glass * m).astype(np.uint8)
        c = np.array(card); c[:, :, 3] = (c[:, :, 3] * vis).astype(np.uint8)
        return over(frame, c, x, y)


class Label:
    """«ВИДЕО С МЕСТА СОБЫТИЙ» plate, bottom-right (owner, Dec 15 2026): red REC dot, title, place · month year.
    items: [{"from": out_t, "to": out_t, "title": "видео с места событий", "sub": "Джонстаун, Гайана · ноябрь 1978"}]"""
    def __init__(self, items, W, H):
        self.items, self.W, self.H, self._c = items, W, H, {}
    def _card(self, it):
        k = (it.get('title'), it.get('sub'))
        if k in self._c: return self._c[k]
        ft, fs = font(F_XB, 24), font(F_SB, 24)
        d = ImageDraw.Draw(Image.new('L', (1, 1)))
        title = it.get('title', 'видео с места событий').upper(); sub = it.get('sub', '')
        tw = max(d.textlength(title, font=ft) + 34, d.textlength(sub, font=fs)) + 44
        hh = 92 if sub else 58
        im = Image.new('RGBA', (int(tw), hh), (0, 0, 0, 0)); dd = ImageDraw.Draw(im)
        dd.rounded_rectangle([0, 0, im.width - 1, hh - 1], radius=14, fill=(14, 14, 16, 170))
        dd.text((22 + 26, 16), title, font=ft, fill=(255, 255, 255, 255))
        if sub: dd.text((22, 52), sub, font=fs, fill=(200, 200, 205, 255))
        self._c[k] = im; return im
    def __call__(self, frame, t):
        it = next((i for i in self.items if i['from'] <= t < i['to']), None)
        if it is None: return frame
        vis = min(1.0, (t - it['from']) / 0.35, (it['to'] - t) / 0.35)
        im = self._card(it).copy(); d = ImageDraw.Draw(im)
        if int(t * 1.6) % 2 == 0 or t - it['from'] < 0.6:      # blinking REC dot
            d.ellipse([22, 22, 36, 36], fill=TH['dot'] + (255,))
        a = np.array(im); a[:, :, 3] = (a[:, :, 3] * max(0, vis)).astype(np.uint8)
        x = self.W - 60 - im.width; y = self.H - 56 - im.height + int((1 - ease_out(vis)) * 16)
        return over(frame, a, x, y)


class Subs:
    """Clean subtitles at the bottom (only on the on-location footage): words appear exactly when spoken,
    white Inter ExtraBold with a soft shadow, the newest word pops in red for a moment."""
    def __init__(self, groups, W, H, size=54, y=None, max_w=1100):
        self.groups, self.W, self.H, self.size, self.max_w = groups, W, H, size, max_w
        self.y = y if y is not None else H - 150
    def __call__(self, frame, t):
        g = next((g for g in self.groups if g[0] <= t < g[1]), None)
        if g is None: return frame
        a, b, ws = g
        shown = [(tw, x) for tw, x in ws if tw <= t + 0.02] or ws[:1]
        f = font(F_XB, self.size)
        d0 = ImageDraw.Draw(Image.new('L', (1, 1)))
        full = ' '.join(x for _, x in ws)
        s = self.size
        if d0.textlength(full, font=f) > self.max_w: s = int(self.size * self.max_w / d0.textlength(full, font=f)); f = font(F_XB, s)
        W_ = d0.textlength(full, font=f); x0 = (self.W - W_) / 2
        lay = Image.new('RGBA', (self.W, s * 2 + 40), (0, 0, 0, 0)); d = ImageDraw.Draw(lay)
        sh = Image.new('RGBA', lay.size, (0, 0, 0, 0)); ds = ImageDraw.Draw(sh)
        x = x0
        fade = min(1.0, (b - t) / 0.2)
        for i, (tw, w) in enumerate(ws):
            ww = d.textlength(w + ' ', font=f)
            if tw <= t + 0.02 or i == 0:
                p = min(1.0, (t - tw) / 0.12) if tw <= t else 1.0
                col = TH['sub_new'] if (t - tw) < 0.25 and i == len(shown) - 1 else TH['sub']
                al = int(255 * max(0.3, p) * fade)
                yy = 14 + (1 - p) * 10
                ds.text((x + 2, yy + 4), w, font=f, fill=(0, 0, 0, int(al * (0.95 if TH['edge'] else 0.8))))
                d.text((x, yy), w, font=f, fill=col + (al,))
            x += ww
        sh = sh.filter(ImageFilter.GaussianBlur(6)); sh.alpha_composite(sh) if TH['edge'] else None; sh.alpha_composite(lay)
        return over(frame, np.array(sh), 0, int(self.y - 14))


class Typer:
    """Text typed in the middle of the screen (owner, Dec 15 2026: instead of subtitles on the archival inserts —
    «будто текст печатается на экране маленьким шрифтом посередине», cleaned grammatical text, not the stutters).
    items: [(t_start, t_end, text, [word output times])]; shown only inside `ranges` (output time) and gone before
    a range ends (the picture changes)."""
    def __init__(self, items, ranges, W, H, size=36, maxw=1080):
        self.items, self.ranges, self.W, self.H, self.size, self.maxw = items, ranges, W, H, size, maxw
        self.f = font(os.path.join('/usr/share/fonts/truetype/jetbrains-mono', 'JetBrainsMono-Medium.ttf'), size)
        self._wrap = {}
    def chars(self, it, t):
        a, b, text, wt = it
        L = len(text)
        if t >= b: return L
        if not wt or t <= wt[0]: return 0
        n = len(wt); k = max(i for i in range(n) if wt[i] <= t)
        nxt = wt[k + 1] if k + 1 < n else b
        f = (k + min(1.0, (t - wt[k]) / max(nxt - wt[k], 1e-3))) / n
        return int(round(min(1.0, f) * L))
    def lines(self, text):
        if text not in self._wrap:
            d = ImageDraw.Draw(Image.new('L', (1, 1))); out, cur = [], ''
            for w in text.split():
                tt = (cur + ' ' + w).strip()
                if d.textlength(tt, font=self.f) > self.maxw and cur: out.append(cur); cur = w
                else: cur = tt
            if cur: out.append(cur)
            self._wrap[text] = out
        return self._wrap[text]
    def __call__(self, frame, t):
        rg = next(((x, y) for x, y in self.ranges if x <= t < y), None)
        if rg is None: return frame
        cand = [it for it in self.items if it[0] - 0.05 <= t]
        if not cand: return frame
        it = cand[-1]
        nxt = next((i for i in self.items if i[0] > it[0]), None)
        if t > it[1] + 2.5 and (nxt is None or True): return frame          # long pause: the text has gone
        vis = min(1.0, (rg[1] - 0.05 - t) / 0.25)                            # gone BEFORE the picture changes
        vis = min(vis, (t - rg[0]) / 0.15 + (1 if it[0] < rg[0] else 0))
        if vis <= 0: return frame
        n = self.chars(it, t); text = it[2]
        full = self.lines(text)
        # reveal n characters over the wrapped lines (layout fixed -> lines never jump)
        shown, left = [], n
        for ln in full:
            shown.append(ln[:max(0, left)]); left -= len(ln) + 1
        lay = Image.new('RGBA', (self.W, self.H), (0, 0, 0, 0)); d = ImageDraw.Draw(lay)
        sh = Image.new('RGBA', (self.W, self.H), (0, 0, 0, 0)); ds = ImageDraw.Draw(sh)
        asc, desc = self.f.getmetrics(); lh = int((asc + desc) * 1.45)
        y = self.H / 2 - lh * len(full) / 2
        col = TH['sub'] if TH.get('edge') else (235, 235, 235)
        # fixed dark plate under the whole sentence (readable on bright sand / sky; never resizes while typing)
        bw_ = max(d.textlength(ln, font=self.f) for ln in full)
        pb = Image.new('RGBA', (self.W, self.H), (0, 0, 0, 0))
        ImageDraw.Draw(pb).rounded_rectangle([(self.W - bw_) / 2 - 34, y - 22, (self.W + bw_) / 2 + 34, y + lh * len(full) - lh + asc + desc + 22],
                                            radius=14, fill=(8, 8, 10, 150))
        sh.alpha_composite(pb.filter(ImageFilter.GaussianBlur(2)))
        last = max((i for i, s_ in enumerate(shown) if s_), default=0)
        for i, (ln, s_) in enumerate(zip(full, shown)):
            x = (self.W - d.textlength(ln, font=self.f)) / 2        # each line centred by its FULL width: no shifting
            if s_:
                ds.text((x + 2, y + 3), s_, font=self.f, fill=(0, 0, 0, 230)); d.text((x, y), s_, font=self.f, fill=col + (255,))
            if i == last and (n < len(text) or int(t * 2.2) % 2 == 0):
                cx = x + d.textlength(s_, font=self.f) + 3
                d.rectangle([cx, y + 4, cx + self.size * 0.5, y + asc + 2], fill=col + (220,))
            y += lh
        sh.alpha_composite(lay)
        a = np.array(sh); a[:, :, 3] = (a[:, :, 3] * max(0.0, min(1.0, vis))).astype(np.uint8)
        return over(frame, a)
