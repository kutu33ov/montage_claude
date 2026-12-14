#!/usr/bin/env bash
# One-time setup of the montage toolkit in a fresh container.
set +e   # never fail the session start; steps below retry
cd "$(dirname "$0")"
for t in 1 2 3; do pip install -q faster-whisper "opencv-python-headless<5" pillow numpy scipy huggingface_hub && break; sleep 10; done
# fonts (Inter, SIL OFL) if the system doesn't have them
if ! fc-list | grep -q "Inter ExtraBold"; then
  mkdir -p ~/.fonts && cp assets/fonts/*.otf ~/.fonts/ && fc-cache -f >/dev/null
fi
# speech model (~1.6 GB) into ./models — retried, and never fails the session start
# (Dec 14 2026: a fresh container hit a DNS error on the first try and the whole session failed to start)
set +e
for try in 1 2 3 4 5; do
HF_HUB_DISABLE_XET=1 python3 - <<'PY' && break
from faster_whisper import WhisperModel
WhisperModel('large-v3-turbo', device='cpu', compute_type='int8', download_root='models')
print('whisper model ok')
from huggingface_hub import hf_hub_download
hf_hub_download('opencv/face_detection_yunet', 'face_detection_yunet_2023mar.onnx', local_dir='models/yunet')
print('yunet ok')
hf_hub_download('Xenova/modnet', 'onnx/model.onnx', local_dir='models/modnet')   # person matte: text behind the speaker
print('modnet ok')
PY
  echo "model download failed (try $try), retrying in $((try*10)) s"; sleep $((try*10))
done
exit 0
