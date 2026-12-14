"""Post hoc count/position swap. Predictions use no truth or true separation."""
import argparse
from collections import defaultdict
import csv
import io
import itertools

import numpy as np

from similarity_audit import ROOT, check_split, decision, matched, unpack, verify


def swap(e, costs, source, locator):
    guess = decision(e[source],costs[source])
    if not guess:
        return [],False
    fits = [opt for opt in e[locator] if len(opt['xy'])==len(guess)]
    if not fits:
        return [],True
    winner = max(fits,key=lambda opt:opt['gain']-len(guess)*costs[locator][1]*(opt['shape']=='ellipse'))
    return winner['xy'],False


def evaluate():
    costs = verify(ROOT)
    scores = defaultdict(list)
    for split in ('repeat','factor'):
        records = unpack(ROOT,split)
        check_split(records,split)
        for r in records:
            truth = np.array(r['xy']).reshape(-1,2)
            if split=='repeat':
                group = ['empty','single','near' if r['gap']<=8 else 'far'][len(truth)]
            else:
                group = 'ratio'+str(r['ratio'])
            for src,loc in itertools.product(costs,repeat=2):
                xy,unavailable = swap(r['e'],costs,src,loc)
                if src==loc:
                    assert not unavailable and decision(r['e'][src],costs[src])==xy
                c,_,_ = matched(truth,xy)
                scores[split,group,src,loc].append([0 if unavailable else c['exact1'],int(unavailable),c['over']])
    for (split,group,src,loc),items in sorted(scores.items()):
        yield [split,group,src,loc,len(items),*np.sum(items,axis=0)]


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--write',action='store_true')
    args = p.parse_args()
    buf = io.StringIO()
    w = csv.writer(buf,lineterminator='\n')
    w.writerow(['split','group','count','coordinates','frames','exact1','unavailable','over'])
    w.writerows(evaluate())
    path = ROOT/'swap.csv'
    if args.write:
        with path.open('x',newline='') as f:
            f.write(buf.getvalue())
    else:
        assert path.read_text()==buf.getvalue()
    print(buf.getvalue(),end='')
