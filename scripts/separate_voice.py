#!/usr/bin/env python3
"""Split a recording into voice / music with HTDemucs (safetensors weights from HF, no pickle).
Usage: separate_voice.py in.wav out_dir [model=htdemucs]  -> out_dir/vocals.wav, out_dir/music.wav (44.1 kHz stereo)"""
import sys, json, subprocess, numpy as np, torch
from safetensors.torch import load_file
from demucs.htdemucs import HTDemucs
from demucs.apply import apply_model
src, out = sys.argv[1], sys.argv[2]; name = sys.argv[3] if len(sys.argv) > 3 else 'htdemucs'
D = '/home/user/montage_claude/models/demucs'
cfg = json.load(open(f'{D}/{name}_config.json'))
m = HTDemucs(**cfg['kwargs']); _sd = load_file(f'{D}/{name}.safetensors'); _sd = {k[6:] if k.startswith('state.') else k: v for k, v in _sd.items()}; m.load_state_dict(_sd); m.eval()
raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', src, '-ac', '2', '-ar', '44100', '-f', 'f32le', '-'], capture_output=True).stdout
x = torch.from_numpy(np.frombuffer(raw, np.float32).reshape(-1, 2).T.copy())
ref = x.mean(0); mu, sd = ref.mean(), ref.std()
with torch.no_grad():
    y = apply_model(m, ((x - mu) / sd)[None], shifts=2, overlap=0.5, split=True, progress=False)[0] * sd + mu
S = cfg['kwargs']['sources']; v = y[S.index('vocals')]; mus = y.sum(0) - v
for nm, a in [('vocals', v), ('music', mus)]:
    p = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'f32le', '-ar', '44100', '-ac', '2', '-i', '-', f'{out}/{nm}.wav'], stdin=subprocess.PIPE)
    p.communicate(a.T.contiguous().numpy().astype(np.float32).tobytes())
print('ok', out)
