#!/usr/bin/env python3
"""Prepare a LONG (YouTube 16:9) project from one or several phone clips.

Usage:  python3 scripts/prep_long.py <project_dir> <clip1> [clip2 ...]
        a clip may carry its own prefilter:  IMG_4397.MOV::night   (presets below) or ::<ffmpeg chain>

Every clip is normalised to 1920x1080, constant 60 fps, BT.709 (prefilter baked in, near-lossless x264 crf 10)
and concatenated in the given order into <project_dir>/src.mp4. Then, like prep.py:
  audio.wav, transcript.json/.txt (VAD, no conditioning -> retakes stay separate), silences.json, faces.json,
  clips.json  [[name, start, end], ...]  where each clip sits inside src.mp4
"""
import json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
PRESETS = {   # owner-approved looks (CLAUDE.md)
    'night': "hqdn3d=5:4:8:6,curves=all='0/0 0.08/0.12 0.25/0.36 0.6/0.72 1/1',eq=saturation=1.06,unsharp=5:5:0.45",
    'warm': "curves=all='0/0.015 0.25/0.23 0.5/0.5 0.75/0.78 1/0.985',colorbalance=rs=-0.04:bs=0.05:rm=-0.02:bm=0.02:rh=0.03:gh=0.01:bh=-0.02,eq=saturation=0.94",
}
proj = os.path.abspath(sys.argv[1]); os.makedirs(f'{proj}/work', exist_ok=True); os.makedirs(f'{proj}/out', exist_ok=True)
W, H, FPS = 1920, 1080, 60

def run(cmd, **kw):
    print('>', ' '.join(cmd)[:160], flush=True)
    return subprocess.run(cmd, check=True, **kw)

def dur(f):
    return float(subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', f],
                                capture_output=True, text=True).stdout)

norm, clips, t0 = [], [], 0.0
for i, arg in enumerate(sys.argv[2:]):
    path, _, pf = arg.partition('::')
    pf = PRESETS.get(pf, pf)
    o = f'{proj}/work/norm_{i:02d}.mp4'
    if not os.path.exists(o):
        vf = (pf + ',' if pf else '') + (f'scale={W}:{H}:force_original_aspect_ratio=decrease:flags=lanczos,'
              f'pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,fps={FPS},format=yuv420p')
        run(['ffmpeg', '-v', 'error', '-y', '-i', path, '-map', '0:v:0', '-map', '0:a:0', '-vf', vf,
             '-c:v', 'libx264', '-preset', 'fast', '-crf', '10', '-colorspace', 'bt709', '-color_primaries', 'bt709',
             '-color_trc', 'bt709', '-c:a', 'pcm_s16le', '-ar', '48000', '-ac', '2', '-f', 'mov', o])
    d = dur(o); norm.append(o); clips.append([os.path.basename(path), round(t0, 3), round(t0 + d, 3)]); t0 += d
lst = f'{proj}/work/concat.txt'
open(lst, 'w').write(''.join(f"file '{n}'\n" for n in norm))
# mov container under the .mp4 name prep.py expects (keeps the PCM audio lossless)
run(['ffmpeg', '-v', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', lst, '-c', 'copy', '-f', 'mov', f'{proj}/src.mp4'])
json.dump(clips, open(f'{proj}/clips.json', 'w'), ensure_ascii=False, indent=1)
# the rest is the shorts prep (transcript, silences, faces) on the joined file
run([sys.executable, f'{HERE}/prep.py', f'{proj}/src.mp4', proj])
