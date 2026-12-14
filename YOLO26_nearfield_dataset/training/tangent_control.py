"""Local mechanism check, not a detection test. Perturb one center or inject a weak source."""
import argparse
import csv
import io
import numpy as np

from tangent_fit import FILTER, OFF, residualize, tangent
from tangent_rule import ROOT
from wide_fit import elliptic_field


def observation(q,k,xy):
    field,_ = elliptic_field(q,k,xy)
    return np.log(abs(field)**2)


def highpass(a):
    return np.einsum('i,ijk->jk',FILTER,a.reshape(5,-1,a.shape[1]))


def measure():
    # One deliberate reference model in the local chart. No detector inputs or test labels.
    q = np.array([[0.,0.,-.081,.066,-3.3,.21,.09]])
    k = .022
    y,x = np.mgrid[-24:24,-24:24]
    keep = ((x+y)%2==1)&((x+.5)**2+(y+.5)**2<=23**2)
    sites = np.column_stack((x[keep],y[keep]))+.5
    xy = (sites[None]+OFF[:,None,:]).reshape(-1,2)
    img,j = tangent(q,k,xy)
    base = np.log1p(img)
    nuisance = highpass(j/(1+img[:,None]))
    for h in [.025,.05,.10,.20,.40,.80]:
        shifted = q.copy()
        shifted[0,0] += h
        d = highpass((observation(shifted,k,xy)-base)[:,None])
        yield ['shift',h,0,np.linalg.norm(d),np.linalg.norm(residualize(d,nuisance))]
    for gap in [0.,1.,2.,4.,6.,8.,10.,12.]:
        extra = q.copy()
        extra[0,0] += gap
        extra[0,2:4] *= .1
        d = highpass((observation(np.vstack([q,extra]),k,xy)-base)[:,None])
        yield ['second',gap,.1,np.linalg.norm(d),np.linalg.norm(residualize(d,nuisance))]


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--write',action='store_true')
    args = p.parse_args()
    buf=io.StringIO()
    w=csv.writer(buf,lineterminator='\n')
    w.writerow(['condition','px','second_amplitude_ratio','before','after','norm_fraction'])
    for name,h,ratio,pre,post in measure():
        w.writerow([name,h,ratio,*np.round([pre,post,post/pre],8)])
    out=ROOT/'results/control.csv'
    if args.write:
        with out.open('x',newline='') as f:
            f.write(buf.getvalue())
    else:
        assert out.read_text()==buf.getvalue()
    print(buf.getvalue())
