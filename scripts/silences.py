#!/usr/bin/env python3
"""Audio pauses for make_short: [[start, end], ...] via ffmpeg silencedetect.
The threshold ADAPTS to the recording level (owner, Dec 2026: quiet indoor takes, speech ≈ -33 dB, were cut by
the old fixed -35 dB → soft word starts/ends were treated as silence and clipped, «обрывки в словах»).
n = noise floor (p10 of 50 ms RMS) + 68% of the speech-to-floor range (≈ -46 dB for quiet indoor takes), clamped to [-60, -35] dB.
Usage: silences.py audio.wav silences.json"""
import sys, re, json, subprocess
import numpy as np

def threshold(wav):
    a = np.frombuffer(subprocess.run(['ffmpeg', '-v', 'error', '-i', wav, '-ac', '1', '-ar', '16000', '-f', 'f32le', '-'],
                                     capture_output=True).stdout, np.float32)
    r = 20 * np.log10(np.sqrt(np.convolve(a ** 2, np.ones(800) / 800, 'valid')[::400]) + 1e-9)
    lo, hi = np.percentile(r, [10, 90])
    return float(np.clip(lo + 0.68 * (hi - lo), -60, -35))

def detect(wav, d=0.25):
    n = threshold(wav)
    p = subprocess.run(['ffmpeg', '-i', wav, '-af', f'silencedetect=n={n:.1f}dB:d={d}', '-f', 'null', '-'],
                       capture_output=True, text=True)
    sil, st = [], 0.0
    for l in p.stderr.splitlines():
        m = re.search(r'silence_start: ([-\d.]+)', l)
        if m: st = max(0.0, float(m.group(1)))
        m = re.search(r'silence_end: ([\d.]+)', l)
        if m: sil.append([st, float(m.group(1))])
    return sil, n

if __name__ == '__main__':
    sil, n = detect(sys.argv[1])
    json.dump(sil, open(sys.argv[2], 'w'))
    print(f'threshold {n:.1f} dB, {len(sil)} pauses')
