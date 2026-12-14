#!/usr/bin/env python3
"""Hide dust / dirt on a static surface (owner, Dec 14 2026: «грязный стол … немного пыли, чтобы видно не было»).

Works when the camera is on a tripod (check: background diff between frames ≈ 1/255):
  1. plate  = per-pixel median of ~80 frames from the static ranges (hands/people averaged away);
  2. clean  = plate with small bright specks removed (grey opening) + smudges flattened (bilateral), only in the
              polygon(s) given (the desk top), feathered;
  3. per frame: where the frame still looks like the plate (nothing in front of the desk), add (clean − plate);
     a hand passing over the desk differs from the plate and is left untouched.

Build:  cleanplate.py build <src> <out_dir> --ranges "2:18,32:40,70:500" --poly "0,776 600,738 600,802 0,862" [--poly …]
Use in long.json:  "cleanplate": {"dir": "work/clean", "ranges": [[0, 19.4], [31.1, 40.9]]}   (source time)
"""
import sys, subprocess, os
import numpy as np, cv2

def grab(src, t, W=1920, H=1080):
    o = subprocess.run(['ffmpeg', '-v', 'error', '-ss', f'{t:.2f}', '-i', src, '-frames:v', '1', '-f', 'rawvideo',
                        '-pix_fmt', 'bgr24', '-'], capture_output=True).stdout
    return np.frombuffer(o, np.uint8).reshape(H, W, 3) if len(o) == W * H * 3 else None

def build(src, out, ranges, polys, k=9):
    os.makedirs(out, exist_ok=True)
    ts = [t for a, b in ranges for t in np.linspace(a, b, int((b - a) / 6) + 2)]
    fr = [f for f in (grab(src, t) for t in ts) if f is not None]
    plate = np.median(np.stack(fr), axis=0).astype(np.uint8)
    mask = np.zeros(plate.shape[:2], np.uint8)
    for p in polys: cv2.fillPoly(mask, [np.array(p, np.int32)], 255)
    op = cv2.morphologyEx(plate, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    clean = cv2.bilateralFilter(op, 9, 18, 7)
    m = cv2.GaussianBlur(mask.astype(np.float32) / 255, (0, 0), 6)
    cv2.imwrite(f'{out}/plate.png', plate)
    cv2.imwrite(f'{out}/clean.png', (plate * (1 - m[:, :, None]) + clean * m[:, :, None]).astype(np.uint8))
    np.save(f'{out}/mask.npy', m)
    print(f'plate from {len(fr)} frames -> {out}')

class CleanPlate:
    def __init__(self, d, ranges):
        self.plate = cv2.imread(f'{d}/plate.png').astype(np.int16)
        clean = cv2.imread(f'{d}/clean.png').astype(np.int16)
        self.m = np.load(f'{d}/mask.npy').astype(np.float32)
        ys, xs = np.where(self.m > 0.01)
        self.box = (ys.min(), ys.max() + 1, xs.min(), xs.max() + 1)
        y0, y1, x0, x1 = self.box
        self.delta = (clean - self.plate)[y0:y1, x0:x1].astype(np.float32)
        self.p = self.plate[y0:y1, x0:x1]; self.mm = self.m[y0:y1, x0:x1]
        self.ranges = ranges
    def __call__(self, frame, t_src):
        if not any(a <= t_src < b for a, b in self.ranges): return frame
        y0, y1, x0, x1 = self.box
        roi = frame[y0:y1, x0:x1]
        d = np.abs(roi.astype(np.int16) - self.p).max(axis=2).astype(np.float32)
        d = cv2.GaussianBlur(d, (0, 0), 3)
        a = (np.clip((32 - d) / 16, 0, 1) * self.mm)[:, :, None]       # only where the desk is really visible
        out = frame.copy()
        out[y0:y1, x0:x1] = np.clip(roi + self.delta * a, 0, 255).astype(np.uint8)
        return out

if __name__ == '__main__' and sys.argv[1] == 'build':
    a = sys.argv
    rng = [tuple(map(float, r.split(':'))) for r in a[a.index('--ranges') + 1].split(',')]
    polys = [[tuple(map(int, pt.split(','))) for pt in a[i + 1].split()] for i, x in enumerate(a) if x == '--poly']
    build(a[2], a[3], rng, polys)
