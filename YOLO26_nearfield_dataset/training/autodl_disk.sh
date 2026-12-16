#!/usr/bin/env bash
# Run from any directory. Paths are relative to the caller.
set -euo pipefail
if [[ $# -lt 2 || $# -gt 3 ]]; then
  echo "Usage: bash autodl_disk.sh DenseRings_v12_2520.zip NEW_DIRECTORY [cuda:0|cpu]" >&2
  exit 2
fi
archive=$(realpath -e -- "$1")
out=$(realpath -m -- "$2")
device=${3:-cuda:0}
cd -- "$(dirname -- "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python - "$archive" "$out" "$device" <<'PY'
import hashlib
from pathlib import Path
import sys
import zipfile
from disk_predict import configure, validate

archive, out, device = sys.argv[1:]
if device not in ('cpu','cuda:0'):
    sys.exit('Choose cpu or cuda:0.')
validate()
configure(device)
with open(archive, 'rb') as f:
    if hashlib.file_digest(f, 'sha256').hexdigest() != '5211b72f5ca204a895302cb974247410ceccf1a4954e3d4e5542b3bcadaed628':
        sys.exit('Unexpected archive digest.')
    f.seek(0)
    with zipfile.ZipFile(f) as z:
        Path(out).mkdir(parents=True, exist_ok=False)
        z.extractall(Path(out) / 'data')
PY
python disk_bench.py "$out/data" "$out/${device%:*}.json" --device "$device" --groups 72 --reps 1
