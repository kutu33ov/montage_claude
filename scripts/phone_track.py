#!/usr/bin/env python3
"""Track a phone held up to the camera (dark screen, front facing) frame by frame.
Seed: the 4 corners of the phone at one time (TL, TR, BR, BL in source pixels). The tracker follows the dark
screen blob near the previous position; the TOP edge (never covered by fingers) + the phone's aspect ratio give
the full quad, so fingers over the lower screen don't shrink it. Output: {"fps", "t0", "quads": [[8 floats]...]}.
Usage: phone_track.py src.mp4 out.json --seed-t 16.0 --seed "652,455 798,455 814,767 667,767" --from 14.7 --to 19.6"""
import sys, json, subprocess, argparse
import numpy as np, cv2

ap = argparse.ArgumentParser()
ap.add_argument('src'); ap.add_argument('out')
ap.add_argument('--seed-t', type=float, required=True); ap.add_argument('--seed', required=True)
ap.add_argument('--from', dest='t0', type=float, required=True); ap.add_argument('--to', dest='t1', type=float, required=True)
ap.add_argument('--fps', type=int, default=60); ap.add_argument('--thr', type=int, default=58)
a = ap.parse_args()
seed = np.array([[float(v) for v in p.split(',')] for p in a.seed.split()], np.float32)
wh = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=width,height', '-of', 'csv=p=0', a.src],
                    capture_output=True, text=True).stdout.split(',')
W, H = int(wh[0]), int(wh[1])

def frames(t0, t1):
    p = subprocess.Popen(['ffmpeg', '-v', 'error', '-ss', f'{t0:.3f}', '-t', f'{t1 - t0:.3f}', '-i', a.src, '-an', '-vf', f'fps={a.fps}',
                          '-f', 'rawvideo', '-pix_fmt', 'gray', '-'], stdout=subprocess.PIPE)
    out = []
    while True:
        b = p.stdout.read(W * H)
        if len(b) < W * H: break
        out.append(np.frombuffer(b, np.uint8).reshape(H, W))
    p.wait(); return out

def geom(q):
    tl, tr, br, bl = q
    top = tr - tl; wdt = np.linalg.norm(top)
    side = ((bl - tl) + (br - tr)) / 2; hgt = np.linalg.norm(side)
    return wdt, hgt

ASPECT = geom(seed)[1] / geom(seed)[0]

def step(g, prev):
    x0, y0 = np.maximum(prev.min(0) - 60, 0).astype(int); x1, y1 = np.minimum(prev.max(0) + 60, [W, H]).astype(int)
    roi = g[y0:y1, x0:x1]
    dark = (cv2.GaussianBlur(roi, (5, 5), 0) < a.thr).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    pm = np.zeros_like(dark); cv2.fillConvexPoly(pm, (prev - [x0, y0]).astype(np.int32), 1)
    pm_in = cv2.erode(pm, np.ones((9, 9), np.uint8))
    m = dark & cv2.dilate(pm, np.ones((31, 31), np.uint8))       # only dark pixels near the last phone position
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n < 2: return prev, 0.0
    ov = [(lab == i)[pm_in > 0].sum() for i in range(1, n)]
    k = 1 + int(np.argmax(ov)); blob = (lab == k).astype(np.uint8)
    cnts, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cnts, key=cv2.contourArea).reshape(-1, 2).astype(np.float32)
    # direction of the phone's long axis from the previous quad, width axis perpendicular
    wdt0, _ = geom(prev)
    u = (prev[1] - prev[0]); u /= np.linalg.norm(u)                 # along the top edge
    v = np.array([-u[1], u[0]], np.float32)
    if v @ (prev[3] - prev[0]) < 0: v = -v
    # refine orientation from the blob's minAreaRect when it's tall enough
    (rcx, rcy), (rw, rh), ang = cv2.minAreaRect(c)
    pu = c @ u; pv = c @ v
    left, right = np.percentile(pu, 1), np.percentile(pu, 99)
    top = np.percentile(pv, 1)
    wdt = right - left
    if not 0.8 < wdt / wdt0 < 1.25: wdt = wdt0; mid = (left + right) / 2; left, right = mid - wdt / 2, mid + wdt / 2
    o = np.array([0, 0], np.float32)
    TL = left * u + top * v; TR = right * u + top * v
    hh = wdt * ASPECT
    q = np.array([TL, TR, TR + hh * v, TL + hh * v], np.float32) + [x0, y0]
    conf = float(blob.sum()) / max(pm.sum(), 1)
    return q, conf

def run(fr, start):
    """optical flow: features on the phone (bezel, notch, reflections, the holding fingers) -> similarity
    transform per frame (RANSAC), applied to the quad. Re-seeded inside the current quad every frame."""
    qs, q, prev = [], start.copy(), None
    for g in fr:
        if prev is not None:
            m = np.zeros_like(prev); cv2.fillConvexPoly(m, q.astype(np.int32), 255)
            m = cv2.dilate(m, np.ones((9, 9), np.uint8))
            p0 = cv2.goodFeaturesToTrack(prev, 200, 0.01, 5, mask=m)
            if p0 is not None and len(p0) >= 6:
                p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, g, p0, None, winSize=(31, 31), maxLevel=4)
                ok = st.ravel() == 1
                if ok.sum() >= 6:
                    M, inl = cv2.estimateAffinePartial2D(p0[ok], p1[ok], method=cv2.RANSAC, ransacReprojThreshold=2.5)
                    if M is not None:
                        q = (q @ M[:, :2].T + M[:, 2]).astype(np.float32)
        qs.append(q.copy()); prev = g
    return qs

fps = a.fps
fwd = frames(a.seed_t, a.t1); bwd = frames(a.t0, a.seed_t)[::-1]
qf = run(fwd, seed); qb = run(bwd, seed)[::-1]
allq = np.array(qb + qf)                                  # from t0 to t1
# temporal smoothing (kills 1-2 px jitter, keeps real motion)
k = cv2.getGaussianKernel(7, 1.4).ravel(); pad = 3
sm = np.array([[np.convolve(np.pad(allq[:, i, j], pad, mode='edge'), k, 'valid') for j in range(2)] for i in range(4)]).transpose(2, 0, 1)
json.dump({'fps': fps, 't0': a.t0, 'quads': sm.reshape(len(sm), 8).round(2).tolist()}, open(a.out, 'w'))
print('tracked', len(sm), 'frames', a.t0, '->', a.t0 + len(sm) / fps)
