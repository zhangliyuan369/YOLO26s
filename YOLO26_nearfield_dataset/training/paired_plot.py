"""Render the paired example and the aggregate results without external assets."""
import argparse
import csv
import hashlib
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np
from PIL import Image

from tangent_rule import records
from paired_audit import ROOT

TEAL,BRICK,INK,GRAY = '#007973','#B54819','#20394D','#536A7B'
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.edgecolor':'#99ACB6','text.color':INK,'axes.labelcolor':INK,
                     'xtick.color':INK,'ytick.color':INK,'axes.titleweight':'bold',
                     'svg.fonttype':'none','pdf.fonttype':42})


def plot(folder):
    data = ROOT/'results'
    rows = records(data/'871001.jsonl.gz')
    with (data/'summary.csv').open() as f:
        count = {(r['method'],r['group']):int(r['exact1']) for r in csv.DictReader(f)
                 if r['net']=='871001'}
    with (data/'paired.csv').open() as f:
        tests = [r for r in csv.DictReader(f) if r['contrast']=='fusion-repeat']
    fig,axes = plt.subplots(2,2,figsize=(10.2,7.45))
    fig.subplots_adjust(left=.082,right=.976,top=.91,bottom=.097,wspace=.30,hspace=.62)
    for ax,bg,label in zip(axes[0],['smooth','texture'],['a   Smooth background','b   Structured background']):
        r = next(r for r in rows if r['file']==f'911001_ellipse_CW_6_{bg}_edge.png')
        a = np.asarray(Image.open(folder/r['file']))
        assert hashlib.sha256(a.tobytes()).hexdigest()==r['pixels']
        ax.imshow(a[:20,120:155],extent=(120,155,20,0),cmap='gray',vmin=92,vmax=178,interpolation='nearest')
        xy = np.asarray(r['xy'])
        ax.scatter(*xy.T,marker='+',c='white',linewidths=1.9,s=100)
        errs = []
        for method,mark,color in [('repeat','o','#FFB45D'),('fusion','s','#39FFFF')]:
            z = np.array(r['pred']['updates'][method])
            dist = np.linalg.norm(xy[:,None]-z,axis=2)
            errs.append(min(max(dist.diagonal()),max(dist[::-1].diagonal())))
            ax.scatter(*z.T,marker=mark,facecolors='none',edgecolors=color,s=126,linewidths=1.6)
        ax.set_title(label,loc='left',pad=9,fontsize=12)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.plot([147,152],[17.7,17.7],lw=2,color='white')
        ax.text(149.5,16.7,'5 px',color='white',ha='center',va='bottom',fontsize=9)
        ax.set_xlabel('Larger error     %.2f px   →   %.2f px'%tuple(errs),labelpad=7)
    fig.legend(handles=[Line2D([],[],ls='',marker=m,mec=c,mfc='none',mew=1.7,ms=9,label=l)
                       for m,c,l in [('+',INK,'True center'),('o',BRICK,'Network refit'),('s',TEAL,'Fusion refit')]],
               loc='center',bbox_to_anchor=(.51,.528),ncol=3,frameon=False)
    ax=axes[1,0]
    groups=['smooth','texture','inside','edge','gap6']
    for i,g in enumerate(groups):
        v=[count[k,g]*100/(320 if g=='gap6' else 640) for k in ('repeat','fusion')]
        ax.plot(v,[i,i],color='#AABAC2',lw=2)
        for j,(m,c) in enumerate([('o',BRICK),('s',TEAL)]):
            ax.scatter(v[j],i,marker=m,color=c,s=44,zorder=3)
        ax.text(101,i,f'{v[1]-v[0]:+.1f}',ha='left',va='center',fontsize=9)
    ax.set(yticks=range(5),yticklabels=['Smooth','Structured','Interior','Edge','6 px gap'],
           xlim=(40,110),ylim=(4.6,-.6),xticks=[40,60,80,100],xlabel='Both centers within 1 px')
    ax.xaxis.set_major_formatter(PercentFormatter(100))
    ax.set_title('c   Localization by condition',loc='left',pad=13,fontsize=12)
    ax.text(101,-.69,'Δ pp',fontsize=9,ha='left')
    ax=axes[1,1]
    for i,row in enumerate(tests):
        v,lo,hi = [float(row[k]) for k in ('delta_pp','low','high')]
        c = INK if i==3 else TEAL
        ax.errorbar(v,i,xerr=[[v-lo],[hi-v]],color=c,marker='D' if i==3 else 'o',capsize=4,lw=1.6)
        ax.text(v,i-.19,f'+{v:.2f}',ha='center',va='bottom',fontsize=9)
    ax.axvline(0,color=GRAY,lw=1,ls='--')
    ax.set(yticks=range(4),yticklabels=['871001','871002','871003','Mean'],
           ylim=(3.5,-.8),xlim=(-.55,10.6),xlabel='Fusion − network refit (percentage points)')
    ax.set_title('d   Paired change by training seed',loc='left',pad=13,fontsize=12)
    for ax in axes[1]:
        ax.grid(axis='x',color='#DFE6EB',lw=.7)
        ax.set_axisbelow(True)
        ax.tick_params(length=0,pad=5)
    return fig


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('images',type=Path)
    p.add_argument('out',type=Path)
    args=p.parse_args()
    plot(args.images).savefig(args.out,dpi=200)
