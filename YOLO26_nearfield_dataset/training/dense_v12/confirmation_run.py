"""Render C with the B camera and run the frozen first decision candidates."""
import argparse
import gzip
import json
import multiprocessing
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor

from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
import disk_camera
import tangent_run
from tangent_rule import sha


def check_code():
    lock = json.loads((ROOT/'results/lock.json').read_text())['code']
    for f in ('disk_camera.py','paired_field.py','tangent_rule.py','tangent_fit.py',
              'tangent_run.py','fringe_fit.py','fringe_net.py','joint_fit.py',
              'wide_fit.py','nearfield_fit.py','dense_v7/fringe.npz','joint_audit.py'):
        assert sha(ROOT.parent/f) == lock[f], f


def render_infer(job):
    folder, seed = job
    rows = disk_camera.save(job)
    return tangent_run.batch((folder,rows))


def run(folder, workers):
    check_code()
    folder.mkdir(parents=True,exist_ok=False)
    jobs = [(folder,i) for i in range(931072,931144)]
    with threadpool_limits(limits=1), ProcessPoolExecutor(workers,
            initializer=tangent_run.initialize,mp_context=multiprocessing.get_context('fork')) as pool, \
            gzip.open(folder/'confirm.jsonl.gz','xt') as archive, (folder/'images.jsonl').open('x') as manifest:
        for rows in pool.map(render_infer,jobs):
            for r in rows:
                print(json.dumps(r,allow_nan=False,separators=(',',':')),file=archive)
                print(json.dumps({k:v for k,v in r.items() if k!='pred'},separators=(',',':')),file=manifest)
            print(rows[0]['seed'],flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--workers',type=int,default=4)
    a=p.parse_args()
    run(a.folder,a.workers)
