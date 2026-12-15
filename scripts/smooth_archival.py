#!/usr/bin/env python3
"""Smooth old low-fps footage inside a 60 fps edit (owner, Dec 15 2026: «в моментах есть лаги в картинке»).

Archival home movies (~18 fps film) were conformed to 60 fps with an irregular 3/4 repeat pattern -> judder.
Inside the given ranges: find the REAL unique frames (diff to the last kept frame), lay them out on an even
timeline over the range, and blend neighbours linearly to exactly 60 fps. Outside the ranges frames are copied.
Duration and frame count stay identical, so transcripts / audio stay in sync.

Usage: smooth_archival.py src.mp4 out.mp4 ranges.json [--thr 1.2]
"""
import json, subprocess, sys
import numpy as np

src, out, rpath = sys.argv[1:4]
THR = float(sys.argv[sys.argv.index('--thr') + 1]) if '--thr' in sys.argv else 1.2
ranges = sorted(json.load(open(rpath)))
W, H, FPS = 1920, 1080, 60

def frames(path, w, h, gray=False):
    p = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', path, '-vf', f'scale={w}:{h}' + (',format=gray' if gray else ''),
                          '-f', 'rawvideo', '-pix_fmt', 'gray' if gray else 'bgr24', '-'], stdout=subprocess.PIPE)
    sz = w * h * (1 if gray else 3)
    while True:
        b = p.stdout.read(sz)
        if len(b) < sz: break
        yield np.frombuffer(b, np.uint8).reshape(h, w) if gray else np.frombuffer(b, np.uint8).reshape(h, w, 3)
    p.wait()

# pass 1 (low-res): unique frames inside each range
rng_of = lambda i: next((k for k, (a, b) in enumerate(ranges) if round(a * FPS) <= i < round(b * FPS)), None)
uniq = {k: [] for k in range(len(ranges))}
last = None
for i, g in enumerate(frames(src, 320, 180, gray=True)):
    k = rng_of(i)
    if k is None: last = None; continue
    g = g.astype(np.int16)
    if last is None or not uniq[k] or np.abs(g - last).mean() > THR:
        uniq[k].append(i); last = g
NTOT = i + 1
for k, (a, b) in enumerate(ranges):
    n = round(b * FPS) - round(a * FPS)
    print(f'range {a:.1f}-{b:.1f}: {len(uniq[k])} unique of {n} frames ({len(uniq[k]) / max(n, 1) * FPS:.1f}/s)', flush=True)

# pass 2 (full-res): even timeline + linear blend
enc = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
                        '-i', src, '-map', '0:v', '-map', '1:a', '-c:v', 'libx264', '-preset', 'fast', '-crf', '12', '-pix_fmt', 'yuv420p',
                        '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-c:a', 'copy', out], stdin=subprocess.PIPE)
keep = {}          # unique frame index -> image (only the ones still needed)
plan = {}          # output frame index -> (u0, u1, w)
for k, (a, b) in enumerate(ranges):
    i0, i1 = round(a * FPS), round(b * FPS); U = uniq[k]
    if len(U) < 2:
        continue
    for j in range(i0, i1):
        p = (j - i0) / max(i1 - i0 - 1, 1) * (len(U) - 1)     # even spacing over the range
        q = int(np.floor(p)); w = p - q
        plan[j] = (U[q], U[min(q + 1, len(U) - 1)], w)
need = {}
for j, (u0, u1, w) in plan.items():
    need.setdefault(u0, []).append(j); need.setdefault(u1, []).append(j)
last_needed = {u: max(js) for u, js in need.items()}
pending, raw = [], {}
for i, f in enumerate(frames(src, W, H)):
    if i in need: keep[i] = f
    if i not in plan: raw[i] = f
    pending.append(i)
    while pending:                                     # emit in order every frame whose sources are decoded
        j = pending[0]
        if j in plan:
            u0, u1, w = plan[j]
            if u0 not in keep or u1 not in keep: break
            img = keep[u0] if w < 1e-3 or u0 == u1 else (keep[u0].astype(np.float32) * (1 - w) + keep[u1].astype(np.float32) * w).astype(np.uint8)
        else:
            img = raw.pop(j)
        enc.stdin.write(np.ascontiguousarray(img).tobytes()); pending.pop(0)
        for u in [u for u in keep if last_needed.get(u, -1) <= j]: keep.pop(u)
enc.stdin.close(); enc.wait()
print('done', out)
