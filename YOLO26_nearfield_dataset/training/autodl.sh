#!/usr/bin/env bash
# Run with bash; this script neither installs packages nor starts or stops cloud instances.
set -euo pipefail
cd "$(dirname "$0")"
export YOLO_OFFLINE=true PYTHONUNBUFFERED=1 MPLBACKEND=Agg
action=${1:-check}
device=${DEVICE:-0}
case "$action" in
  check|train) [[ $# -le 1 ]] || exit 2 ;;
  resume|collect) [[ $# -eq 2 ]] || { echo "Specify the full path to the run directory" >&2; exit 2; } ;;
  *) echo "Usage: bash autodl.sh {check|train|resume RUN_DIR|collect RUN_DIR}" >&2; exit 2 ;;
esac
python - "$device" <<'PY'
import hashlib, json, sys
from pathlib import Path
import torch, torchvision, ultralytics
import cv2, numpy, scipy, polars
print("torch", torch.__version__, "torchvision", torchvision.__version__, "ultralytics", ultralytics.__version__)
if ultralytics.__version__ != '8.4.12':
    sys.exit("Use ultralytics==8.4.12 for this baseline")
if sys.argv[1] != 'cpu':
    if not torch.cuda.is_available():
        sys.exit("A CUDA PyTorch environment is required for the GPU run")
    print(torch.cuda.get_device_name(0))
    torchvision.ops.nms(torch.tensor([[0.,0.,1.,1.]], device='cuda'), torch.ones(1, device='cuda'), .5)
for name in ('WEIGHTS_SOURCE.json','WEIGHTS_SOURCE_yolo26s.json'):
    meta = json.loads((Path('weights')/name).read_text(encoding='utf-8-sig'))
    digest = hashlib.sha256((Path('weights')/meta['filename']).read_bytes()).hexdigest()
    if digest != meta['expected_sha256']:
        sys.exit('Unexpected pretrained weight file: '+meta['filename'])
PY
case "$action" in
  check)
    python -m unittest discover -s . -p 'test_*.py' -v
    python train_yolo26s.py --check-only --device "$device" ;;
  train)
    python train_yolo26s.py --device "$device" --epochs 50 --batch 4 --bundle ;;
  resume)
    python train_yolo26s.py --device "$device" --resume "$2/weights/last.pt" --bundle ;;
  collect)
    python baseline_bundle.py "$2" --device "$device" ;;
esac
