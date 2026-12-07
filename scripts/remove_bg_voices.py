#!/usr/bin/env python3
"""Remove OTHER people's voices behind the owner's voice (owner, Dec 2026: «голоса на фоне»).
Input: a voice stem (e.g. vocals.wav from separate_voice.py). MossFormer2_SS_16K (clearvoice, HF alibabasglab) splits
it into 2 speakers at 16 kHz; the owner's track (highest correlation) is used only as a MASK on the full-band 44.1 kHz
stem, so the voice keeps its quality. Optional words.json ([[s, e, word], ...]) silences everything outside his words.
Usage: remove_bg_voices.py vocals.wav out.wav [words.json]"""
import sys, json, subprocess, tempfile, os
import numpy as np
from scipy.signal import stft, istft
from scipy.ndimage import uniform_filter

def rd(f, sr):
    return np.frombuffer(subprocess.run(['ffmpeg', '-v', 'error', '-i', f, '-ac', '1', '-ar', str(sr), '-f', 'f64le', '-'],
                                        capture_output=True).stdout, np.float64)
src, out = sys.argv[1], sys.argv[2]; words = sys.argv[3] if len(sys.argv) > 3 else None
SR = 44100
with tempfile.TemporaryDirectory() as td:
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', src, '-ac', '1', '-ar', '16000', f'{td}/v16.wav'], check=True)
    cache = out + '.spk.npy'
    if os.path.exists(cache): res = list(np.load(cache))
    else:
        from clearvoice import ClearVoice
        res = ClearVoice(task='speech_separation', model_names=['MossFormer2_SS_16K'])(input_path=f'{td}/v16.wav', online_write=False)
        np.save(cache, np.stack([np.asarray(x, np.float32).squeeze() for x in res]))
    v16 = rd(f'{td}/v16.wav', 16000)
spk = [np.asarray(x, np.float64).squeeze() for x in res]
n = min([len(v16)] + [len(s) for s in spk])
spk = [s[:n] for s in spk]
coef, *_ = np.linalg.lstsq(np.stack(spk, 1), v16[:n], rcond=None)
spk = [c * s for c, s in zip(coef, spk)]
me = int(np.argmax([abs(np.corrcoef(s, v16[:n])[0, 1]) for s in spk]))
def up(x):
    return np.frombuffer(subprocess.run(['ffmpeg', '-v', 'error', '-f', 'f64le', '-ar', '16000', '-ac', '1', '-i', '-', '-ar', str(SR),
                                         '-f', 'f64le', '-'], input=x.tobytes(), capture_output=True).stdout, np.float64)
v = rd(src, SR); t0 = up(spk[me]); t1 = up(sum(s for i, s in enumerate(spk) if i != me)); L = min(len(v), len(t0), len(t1))
kw = dict(fs=SR, nperseg=2048, noverlap=2048 - 512)
f, _, V = stft(v[:L], **kw); _, _, X0 = stft(t0[:L], **kw); _, _, X1 = stft(t1[:L], **kw)
P0, P1 = np.abs(X0) ** 2, np.abs(X1) ** 2
M = uniform_filter(P0 / (P0 + P1 + 1e-12), (3, 3))
band = (f > 2000) & (f < 7400)
M[f > 7400] = (P0[band].sum(0) / (P0[band].sum(0) + P1[band].sum(0) + 1e-12))[None, :]   # 16 kHz model has no high band
M = np.clip(M, 0.03, 1) ** 1.3
# sibilants («-ся», «с», «ш») inside HIS words: the 16 kHz model gives them to the other speaker → «отдалится» became
# «отдалит» (owner, Dec 2026). Inside his words (+tail) the band above 3 kHz is never pulled below 0.85.
_W = json.load(open(words)) if words else []
if _W:
    tt = np.arange(M.shape[1]) * 512 / SR
    inw = np.zeros(len(tt), bool)
    for s_, e_, *_ in _W: inw |= (tt >= s_ - 0.05) & (tt <= e_ + 0.15)
    hi = f > 3000
    M[np.ix_(hi, inw)] = np.maximum(M[np.ix_(hi, inw)], 0.85)
_, y = istft(V * M, **kw)
if words:
    m = np.zeros(len(y))
    for s, e, *_ in json.load(open(words)): m[max(0, int((s - 0.12) * SR)):int((e + 0.18) * SR)] = 1
    k = int(0.04 * SR); m = np.convolve(m, np.ones(k) / k, 'same'); y = y * (0.01 + 0.99 * m)
subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'f64le', '-ar', str(SR), '-ac', '1', '-i', '-', out], input=y.tobytes(), check=True)
print('ok', out, 'speaker', me, 'coef', np.round(coef, 3))
