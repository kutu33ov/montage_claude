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
        if self.prev is not None and self.prev.shape == m.shape: m = 0.6 * m + 0.4 * self.prev   # calmer edges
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
                tw = d.textlength(' '.join(x['t'] for x in ln), font=font(F_BLACK, self.BIG))
                bigs.append(int(self.BIG * min(1.0, maxw / tw)))
        small = min(self.SMALL, max(30, int(0.4 * min(bigs)))) if bigs else self.SMALL
        for ln in it['lines']:
            big = ln[0]['big']
            size = int(self.BIG * min(1.0, maxw / d.textlength(' '.join(x['t'] for x in ln), font=font(F_BLACK, self.BIG)))) if big else small
            f = font(F_BLACK if big else F_XB, size)
            tw = d.textlength(' '.join(x['t'] for x in ln), font=f)
            if tw > maxw: size = int(size * maxw / tw); f = font(F_BLACK if big else F_XB, size)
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
        y0 = cy - bh / 2 - 30 * out_p
        for r in rows:
            for tk, x in zip(r['ln'], r['xs']):
                p = (t - tk['o']) / (0.22 if r['big'] else 0.16)
                if p <= 0: continue
                sc = ease_back(p) if r['big'] else ease_out(p)
                a = int(255 * min(1.0, p * 1.8) * (1 - out_p))
                if a <= 0: continue
                tw = d.textlength(tk['t'], font=r['f'])
                if it['side'] == 'left': bx = margin + x
                else: bx = W - margin - r['w'] + x
                # fly in: big words drop from above with overshoot, small words slide sideways
                dx = 0 if r['big'] else (1 - sc) * (-60 if it['side'] == 'left' else 60)
                dy = (1 - sc) * (-70 if r['big'] else 0)
                col = RED if tk['red'] else (255, 255, 255)
                if r['big'] and p < 1:   # scale-in for big words (draw onto its own tile)
                    s = 0.6 + 0.4 * min(sc, 1.08)
                    tile = Image.new('RGBA', (int(tw) + 40, r['h'] + 60), (0, 0, 0, 0))
                    ImageDraw.Draw(tile).text((20, 10), tk['t'], font=r['f'], fill=col + (a,))
                    tile = tile.resize((max(1, int(tile.width * s)), max(1, int(tile.height * s))), Image.BICUBIC)
                    cx_, cy_ = bx + tw / 2, y0 + r['y'] + r['h'] / 2 + dy
                    layer.alpha_composite(tile, (int(cx_ - tile.width / 2), int(cy_ - tile.height / 2)))
                    ds.text((bx + dx, y0 + r['y'] + dy + 4), tk['t'], font=r['f'], fill=(0, 0, 0, int(a * 0.35)))
                else:
                    d.text((bx + dx, y0 + r['y'] + dy), tk['t'], font=r['f'], fill=col + (a,))
                    ds.text((bx + dx, y0 + r['y'] + dy + 4), tk['t'], font=r['f'], fill=(0, 0, 0, int(a * 0.45)))
        shadow = shadow.filter(ImageFilter.GaussianBlur(10))
        shadow.alpha_composite(layer)
        lay = np.array(shadow)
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
        fl, ft, fr, fp, ff = font(F_SB, 22), font(F_BLACK, 66), font(F_XB, 34), font(F_XB, 18), font(F_XB, 26)
        rh = 84; hh = pad + 34 + 80 + 10 + rh * len(p['rows']) + (70 if footer else 20)
        im = Image.new('RGBA', (W, hh), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
        y = pad
        if label:
            d.ellipse([pad, y + 8, pad + 10, y + 18], fill=RED + (255,))
            d.text((pad + 22, y), label, font=fl, fill=(205, 205, 210, 255), spacing=2); y += 34
        d.text((pad, y), title, font=ft, fill=(255, 255, 255, 255)); y += 90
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
                d.rounded_rectangle([x0, yc - 19, x1, yc + 19], radius=19, fill=RED + (a,))
                d.text((x0 + 18, yc - 11), tg, font=fp, fill=(255, 255, 255, a))
            y += rh
        d.line([pad, y, W - pad, y], fill=(255, 255, 255, 40), width=2)
        if footer:
            y += 26; d.text((pad, y), footer, font=ff, fill=RED + (255,))
            fw = d.textlength(footer, font=ff) + 18
            prog = ease_out((t - p['t0'] - 0.6) / max(p['t1'] - p['t0'] - 1.2, 0.5))
            d.line([pad + fw, y + 16, pad + fw + 160, y + 16], fill=(255, 255, 255, 50), width=4)
            d.line([pad + fw, y + 16, pad + fw + 160 * prog, y + 16], fill=RED + (255,), width=4)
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
