"""Post hoc audit of first-decision scores; never changes production thresholds.

Use only archived singles for each cutoff. Test-frontier rows consult labels
and are diagnostic only. No coordinate refit or rescue is applied.
"""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from first_decision import ROOT, METHODS, LOCK, choose, matched, records
from tangent_rule import score

DATA = ROOT/'results'
DRAWS = np.random.default_rng(931).integers(0,72,(10000,72))


class Sample:
    def __init__(self, name, start, count):
        self.rows = records(DATA/(name+'.jsonl.gz'))
        assert len({r['file'] for r in self.rows}) == len(self.rows) == count*28
        self.seed = np.array([r['seed'] for r in self.rows])
        self.pixels = {r['pixels'] for r in self.rows}
        assert len(self.pixels) == len(self.rows)
        self.n = np.array([len(r['xy']) for r in self.rows])
        assert set(self.seed) == set(range(start,start+count))
        for g in set(self.seed):
            assert np.array_equal(np.bincount(self.n[self.seed==g]),[4,8,16])
        self.texture = np.array([r['field']=='texture' for r in self.rows])
        self.correct = np.zeros(len(self.rows),bool)
        self.scores = np.full((len(self.rows),2),-np.inf)
        for i,r in enumerate(self.rows):
            p = r['pred']
            s,d = p['single'],p['double']
            assert not (d and not s), 'revisit single-absent candidates'
            if s and d and (s[0]>.06 or d[0]>.12):
                self.scores[i] = [score(p,m) for m in METHODS]
                if self.n[i]==2:
                    self.correct[i] = matched(np.array(r['xy']),d[1])[0]['exact1']

    def cut(self, budget, omit=None):
        mask = (self.n==1)&(self.seed!=omit)
        cuts = np.sort(self.scores[mask],axis=0)[-1-budget]
        assert np.isfinite(cuts).all()
        assert ((self.scores[mask]>cuts).sum(axis=0)<=budget).all()
        return cuts

    def evaluate(self, cuts, verify=False):
        doubles = self.scores>cuts
        ok = doubles & self.correct[:,None]
        if verify:
            thresholds = dict(zip(METHODS,cuts))
            for i,r in enumerate(self.rows):
                for j,m in enumerate(METHODS):
                    q = choose(r['pred'],m,thresholds)
                    assert doubles[i,j] == (len(q)==2)
                    if self.n[i]==2:
                        assert ok[i,j] == matched(np.array(r['xy']),q)[0]['exact1']
        assert not doubles[self.n==0].any()
        out = {}
        for i,m in enumerate(METHODS):
            out[m+'_cut'] = float(cuts[i])
            out[m+'_splits'] = int(doubles[self.n==1,i].sum())
            out[m+'_pairs'] = int(ok[:,i].sum())
            out[m+'_smooth'] = int(ok[~self.texture,i].sum())
            out[m+'_texture'] = int(ok[self.texture,i].sum())
        change = ok[:,1].astype(int)-ok[:,0]
        diff = np.bincount(self.seed-931000,weights=change)*100/16
        lo,hi = np.percentile(diff[DRAWS].mean(1),[2.5,97.5])
        return dict(**out,plus=int(sum(change>0)),minus=int(sum(change<0)),
                    delta_pp=round(diff.mean(),4),fixed_low=round(lo,4),fixed_high=round(hi,4))


def analyse():
    lock = json.loads((DATA/'lock.json').read_text())
    assert hashlib.sha256((DATA/'cal_871001.jsonl.gz').read_bytes()).hexdigest()==lock['calibration']
    cal = Sample('cal_871001',930000,18)
    assert sum(np.isfinite(cal.scores[cal.n==1,0]))==48
    meta = None
    for net in (871001,871002,871003):
        test = Sample(f'test_{net}',931000,72)
        assert not cal.pixels & test.pixels
        now = [(r['file'],r['pixels'],r['xy']) for r in test.rows]
        if meta is None:
            meta = now
        assert meta==now
        def row(source,budget,cuts,omit='',verify=False):
            return dict(net=net,source=source,budget=budget,omit=omit,
                        **test.evaluate(cuts,verify))
        fixed = row('original','',np.array([LOCK[k] for k in METHODS]),verify=True)
        if net==871001:
            assert (fixed['gain_pairs'],fixed['projected_pairs'])==(706,855)
        yield fixed
        if net==871001:
            for k in range(5):
                yield row('calibration',k,cal.cut(k),verify=True)
                for omitted in range(930000,930018):
                    yield row('leave_one_out',k,cal.cut(k,omitted),omitted)
        # The loosest threshold at a given split cap maximizes complete pairs
        # because all raw double coordinates are held fixed.
        for k in range(13):
            result = row('test_diagnostic',k,test.cut(k),verify=k in (0,1,6,12))
            assert result['gain_splits']==result['projected_splits']==k
            for key in ('fixed_low','fixed_high'):
                result[key] = ''  # cutoff uses test outcomes, no inferential interval
            yield result


if __name__=='__main__':
    import sys
    rows = list(analyse())
    writer = csv.DictWriter(sys.stdout,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
