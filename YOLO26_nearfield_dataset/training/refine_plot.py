"""Draw V11 evidence for the initial failure and the separate follow-up."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from refine_rule import ROOT,NETS,eligible
from tangent_rule import records

NAVY,TEAL,RUST,GRAY = '#183652','#007970','#B14F1E','#65809A'
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.edgecolor':'#B1C1CA','text.color':NAVY,'axes.labelcolor':NAVY,
                     'xtick.color':NAVY,'ytick.color':NAVY,'axes.titleweight':'bold',
                     'pdf.fonttype':42,'svg.fonttype':'none'})


def figure(folder):
    def rows(name):
        with (folder/(name+'.csv')).open() as f:
            return list(csv.DictReader(f))
    fig,axs=plt.subplots(2,2,figsize=(11.2,7.7))
    fig.subplots_adjust(left=.132,right=.966,bottom=.09,top=.927,hspace=.54,wspace=.45)
    a,b,c,d=axs.ravel()
    cal=records(folder/'cal/871001.jsonl.gz')
    inf=[r for r in rows('influence') if r['net']=='871001' and r['method']=='late']
    cut=float(inf[0]['threshold'])
    for i in range(16):
        vals=sorted(r['pred']['late'] for r in cal if len(r['xy'])==1 and r['seed']==920000+i
                    and eligible(r['pred']))
        a.scatter(np.linspace(i-.20,i+.20,len(vals)),vals,color=RUST if i==3 else GRAY,s=13)
    a.axhline(cut,ls='--',color=RUST,lw=1.4)
    a.text(15.4,cut+.016,'Threshold %.4f'%cut,color=RUST,ha='right')
    a.set(ylim=(-.32,.59),xlabel='Calibration geometry (seed − 920000)',ylabel='Post-refit score',
          xticks=range(0,16,2))
    a.set_title('a   Single-ring calibration, seed 871001',loc='left',pad=10)
    summary={(r['net'],r['method']):int(r['exact1']) for r in rows('summary')
             if r['split']=='test' and r['group']=='pair'}
    x=np.arange(3)
    for j,(key,label,color) in enumerate([('early','Before',GRAY),('late','After',RUST)]):
        vals=[summary[str(n),key]/1536*100 for n in NETS]
        bars=b.bar(x+.34*(j-.5),vals,.32,color=color,label=label)
        b.bar_label(bars,fmt='%.1f',fontsize=9,padding=3)
    b.set(xticks=x,xticklabels=NETS,ylim=(0,109),ylabel='Both centers within 1 px',xlabel='Training seed')
    b.yaxis.set_major_formatter(PercentFormatter(100))
    b.legend(loc="upper center",ncol=2,frameon=False,fontsize=9,bbox_to_anchor=(.5,1.03))
    b.set_title('b   Initial test, 1,536 pairs',loc='left',pad=10)
    val={r['method']:r for r in rows('validation') if r['net']=='871001' and r['group']=='pair'}
    keys=['gain','after','after_gain','joint','early_joint']
    names=['Gain','Score','Gain × score','Three factors','Pre-refit factors']
    for i,k in enumerate(keys):
        exact=int(val[k]['exact1'])-int(val['v10']['exact1'])
        added=int(val[k]['added'])
        c.barh(i,exact,color=TEAL,height=.52)
        c.barh(i,added-exact,color='#D5DFE6',left=exact,height=.52)
        c.text(added+1,i,f'{exact}/{added}',va='center',fontsize=9)
    c.set(yticks=range(len(keys)),yticklabels=names,xlim=(0,89),ylim=(4.6,-.6),
          xlabel='Correctly localized / newly accepted')
    c.set_title('c   Follow-up, 1,280 pairs, seed 871001',loc='left',pad=10)
    comps={(r['net'],r['contrast']):r for r in rows('comparisons') if r['group']=='pair'}
    for j,(key,label,color) in enumerate([('joint-v10','vs. v10',GRAY),('joint-gain','vs. gain',TEAL)]):
        for i,n in enumerate(['871001','871002','871003','mean']):
            r=comps[n,key]
            v,lo,hi=[float(r[k]) for k in ('delta_pp','low','high')]
            d.errorbar(v,i+.30*(j-.5),xerr=[[v-lo],[hi-v]],color=color,capsize=3,
                       marker='o' if i<3 else 'D',label=label if not i else None)
    d.axvline(0,ls='--',lw=1,color=NAVY)
    d.set(yticks=range(4),yticklabels=[*NETS,'Mean'],ylim=(3.6,-1.1),xlabel='Paired change (percentage points)')
    d.legend(frameon=False,ncol=2,loc='upper right',fontsize=9)
    d.set_title('d   Three-factor check, 95% intervals',loc='left',pad=10)
    for ax in axs.flat:
        ax.grid(axis='x' if ax in [c,d] else 'y',color='#E2E9EE',lw=.7)
        ax.set_axisbelow(True)
        ax.tick_params(length=0,pad=5)
    return fig


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    args=p.parse_args()
    figure(ROOT/'results').savefig(args.out,dpi=190)
