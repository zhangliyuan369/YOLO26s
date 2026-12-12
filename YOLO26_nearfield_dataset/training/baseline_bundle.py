"""Collect a completed baseline and diagnostics into a local transfer archive, without images or caches."""
import argparse
import json
import zipfile
from datetime import datetime
from pathlib import Path

from train_yolo26_baseline import sha256


def collect(run, diagnostics):
    weights = run/'weights/best.pt'
    digest = sha256(weights)
    for file, key in ((run/'run_summary.json','best_weights_sha256'),
                      (diagnostics/'summary.json','weights_sha256'),
                      (diagnostics/'ring_centers/results.json','weights_sha256')):
        if json.loads(file.read_text(encoding='utf-8'))[key] != digest:
            raise ValueError(f'Weight identity mismatch in {file.name}')
    dest = run/f"baseline_{datetime.now():%Y%m%d_%H%M%S_%f}.zip"
    files = [run/p for p in ('weights/best.pt','args.yaml','run_summary.json','results.csv',
                             'native_validation_check.json','train_yolo26_baseline.py')]
    paths = ['summary.json','detections.csv','pair_controls.csv','ring_centers/results.json',
             'ring_centers/by_scene.csv','ring_centers/centers.csv','2048/predictions.json']
    with zipfile.ZipFile(dest, 'x', zipfile.ZIP_DEFLATED) as archive:
        for file in files:
            archive.write(file, file.relative_to(run))
        for p in paths:
            archive.write(diagnostics/p, 'diagnostics/'+p)
    with zipfile.ZipFile(dest) as archive:
        if archive.testzip() is not None:
            raise RuntimeError('Invalid bundle')
    print(f'LOCAL RESULT ZIP: {dest}', flush=True)
    return dest


def finish(run, device):
    from evaluate_baseline import evaluate
    from ring_center_study import run as analyze
    diagnostics = run/'diagnostics'
    if diagnostics.exists():
        diagnostics = run/f"diagnostics_{datetime.now():%Y%m%d_%H%M%S_%f}"
    evaluate(run/'weights/best.pt', diagnostics, device)
    analyze(diagnostics, diagnostics/'ring_centers')
    return collect(run, diagnostics)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    finish(args.run.resolve(), args.device)
