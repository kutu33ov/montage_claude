"""Phone highlight effect (owner, Dec 2026): when he takes out the phone, its screen lights up with a text
(«HELP»), the rest of the frame dims, and the screen's light spills softly onto the hand / face.
Uses a quad track from phone_track.py. Only DARK pixels inside the screen quad are replaced, so fingers over the
screen stay in front. Config (global or per short in config.json):
  "phone_fx": {"track": "projects/x/phone.json", "on": 14.85, "off": 19.35, "text": "HELP",
               "dim": 0.6, "glow": 0.55, "color": [215, 25, 40]}"""
import json, os
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter

FONT = '/usr/share/fonts/opentype/inter/Inter-Black.otf'
if not os.path.exists(FONT):
    FONT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'assets/fonts/Inter-Black.otf')

def screen_image(text, color, w=460, h=1000):
    """the lit screen: deep colour radial gradient + big white text with a soft glow (BGR, float 0..1)"""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.sqrt(((xx - w / 2) / w) ** 2 + ((yy - h * 0.45) / h) ** 2)
    c = np.array(color[::-1], np.float32) / 255
    bg = c[None, None] * (1.05 - 0.75 * np.clip(r * 1.5, 0, 1))[..., None]
    im = Image.new('L', (w, h), 0); d = ImageDraw.Draw(im)
    s = 200
    while d.textlength(text, font=ImageFont.truetype(FONT, s)) > w * 0.82: s -= 4
    f = ImageFont.truetype(FONT, s); tw = d.textlength(text, font=f)
    d.text(((w - tw) / 2, h * 0.45 - s * 0.62), text, font=f, fill=255)
    glow = np.asarray(im.filter(ImageFilter.GaussianBlur(18)), np.float32) / 255
    txt = np.asarray(im, np.float32) / 255
    out = bg + glow[..., None] * 0.55 * np.float32([0.85, 0.9, 1.0])
    out = out * (1 - txt[..., None]) + txt[..., None] * np.float32([0.97, 0.98, 1.0])
    return np.clip(out, 0, 1)

class PhoneFX:
    def __init__(self, cfg):
        self.c = cfg
        d = json.load(open(cfg['track']))
        self.fps, self.t0 = d['fps'], d['t0']
        self.Q = np.array(d['quads'], np.float32).reshape(-1, 4, 2)
        self.on, self.off = cfg.get('on', self.t0), cfg.get('off', self.t0 + len(self.Q) / self.fps)
        self.scr = np.clip(screen_image(cfg.get('text', 'HELP'), cfg.get('color', [215, 25, 40])) * cfg.get('gain', 1.0), 0, 1)

    def level(self, t):
        if t < self.on or t > self.off: return 0.0
        a = min((t - self.on) / 0.25, 1.0, (self.off - t) / 0.3)
        return float(np.clip(a, 0, 1))

    def __call__(self, fr, t, bx=0):
        a = self.level(t)
        if a <= 0: return fr
        i = int(np.clip(round((t - self.t0) * self.fps), 0, len(self.Q) - 1))
        q = self.Q[i] - [bx, 0]
        h, w = fr.shape[:2]
        # screen = inside the quad (minus the bezel), and only where the pixels are dark (fingers stay on top)
        ctr = q.mean(0); qi = ctr + (q - ctr) * np.float32([0.93, 0.965])
        poly = np.zeros((h, w), np.float32); cv2.fillConvexPoly(poly, qi.astype(np.int32), 1, cv2.LINE_AA)
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        dark = np.clip((self.c.get('dark_thr', 75) - g) / 20, 0, 1)
        m = cv2.GaussianBlur(poly * dark, (0, 0), 1.2)
        sh, sw = self.scr.shape[:2]
        M = cv2.getPerspectiveTransform(np.float32([[0, 0], [sw, 0], [sw, sh], [0, sh]]), qi.astype(np.float32))
        scr = cv2.warpPerspective(self.scr, M, (w, h), flags=cv2.INTER_LINEAR)
        on = min((t - self.on) / 0.12, 1.0)                 # quick power-on flash
        bright = 1.0 + 0.25 * max(0.0, 1 - abs(on - 0.7) / 0.3) if on < 1 else 1.0
        f = fr.astype(np.float32) / 255
        # dim everything except the phone (soft edge around it)
        ph = np.zeros((h, w), np.float32); cv2.fillConvexPoly(ph, q.astype(np.int32), 1)
        keep = cv2.GaussianBlur(cv2.dilate(ph, np.ones((25, 25), np.uint8)), (0, 0), 30)
        dimk = 1 - self.c.get('dim', 0.6) * a * (1 - np.clip(keep * 1.3, 0, 1))
        f = f * dimk[..., None]
        # light spill from the screen onto the hand / face
        glow = cv2.GaussianBlur(scr * m[..., None], (0, 0), 45) * self.c.get('glow', 0.55) * a * 2.2
        f = f + glow * (1 - m[..., None])
        # the lit screen
        f = f * (1 - (m * a)[..., None]) + scr * (m * a * bright)[..., None]
        return (np.clip(f, 0, 1) * 255).astype(np.uint8)
