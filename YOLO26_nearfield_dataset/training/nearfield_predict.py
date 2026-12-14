"""Research inference for synthetic 256 px crops. No component diagnosis."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from threadpoolctl import threadpool_limits

from nearfield_fit import analyze,validate
from nearfield_register import register
from nearfield_run import HERE,sha


def image(path):
    with Image.open(path) as im:
        if im.mode!='L':
            raise ValueError('Use an unscaled grayscale uint8 image')
        pixels = np.asarray(im)
    validate(pixels)
    return pixels


def predict(gray,reference=None):
    output = dict(units='px',first_pixel_center=[.5,.5],mode='single')
    if reference is not None:
        aligned,shift,valid = register(gray,reference)
        output.update(shift_query_to_reference=shift,registration_valid=valid,
                      mode='registered' if valid else 'unregistered_fallback')
        reference = aligned
    result = analyze(gray,reference)
    return dict(**output,envelope=result['choice'],candidates=result['adaptive'])


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('query',type=Path)
    p.add_argument('--reference',type=Path)
    args = p.parse_args()
    result_dir = HERE/'dense_v6/results'
    lock = json.loads((result_dir/'lock.json').read_text())
    reg = json.loads((result_dir/'registration.json').read_text())
    if (sha(result_dir/'lock.json')!=reg['base'] or sha(HERE/'nearfield_register.py')!=reg['register']
            or any(sha(HERE/k)!=v for k,v in lock['code'].items())):
        p.error('Benchmark code changed')
    cv2.setNumThreads(1)
    with threadpool_limits(limits=1):
        print(json.dumps(predict(image(args.query),image(args.reference) if args.reference else None),
                         allow_nan=False))
