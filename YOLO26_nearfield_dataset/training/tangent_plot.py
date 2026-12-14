"""Figures from the archived scores and reproducible synthetic crops."""
import argparse
import csv
import hashlib
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np
from PIL import Image
from pathlib import Path

from tangent_rule import ROOT, records, score

TEAL, RUST, NAVY = '#00796F','#BC521C','#24384E'
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
    'axes.edgecolor':'#95A5AC','axes.titleweight':'bold','text.color':NAVY,'axes.labelcolor':NAVY,
    'xtick.color':NAVY,'ytick.color':NAVY,'svg.fonttype':'none'})
data = ROOT/'results'


def examples(folder):
    rows = {r['file']:r for r in records(data/'standard.jsonl.gz')}
    cuts = json.loads((data/'lock.json').read_text())['thresholds']
    fig,axs = plt.subplots(2,3,figsize=(8.8,5.65),gridspec_kw={'width_ratios':[1,1,1.18]})
    fig.subplots_adjust(left=.04,right=.972,bottom=.105,top=.91,hspace=.25,wspace=.24)
    for col,title in enumerate(['Input crop','Two-center proposal','Score / threshold']):
        axs[0,col].set_title(title,fontsize=12,pad=11)
    for i,name in enumerate(('891001_01.png','891001_12.png')):
        r = rows[name]
        p = r['pred']
        with Image.open(folder/name) as im:
            img = np.asarray(im)
        assert hashlib.sha256(img.tobytes()).hexdigest()==r['pixels']
        x,y = np.clip(np.rint(np.mean(r['xy'],axis=0)).astype(int)-24,0,208)
        for ax in axs[i,:2]:
            ax.imshow(img[y:y+48,x:x+48],extent=(x,x+48,y+48,y),vmin=95,vmax=183,
                      cmap='gray',interpolation='nearest')
            ax.set(xticks=[],yticks=[])
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.text(.035,.035,('a   Single','b   Pair at edge')[i],color='white',ha='left',
                    transform=ax.transAxes,fontsize=9,bbox=dict(facecolor='#142B3E',edgecolor='none',alpha=.88))
        b = axs[i,1]
        b.scatter(*np.asarray(p['double'][1]).T,marker='o',s=106,facecolors='none',
                  edgecolors='#ffdc58',lw=1.7)
        b.scatter(*np.asarray(r['xy']).T,marker='+',s=73,c='#006B9C',lw=2.1)
        a = axs[i,2]
        a.axvline(1,ls='--',color=NAVY,lw=1.2)
        for j,(m,color,label) in enumerate([('gain',RUST,'Gain'),('projected',TEAL,'Projected')]):
            z = score(p,m)/cuts[m]
            a.barh(1-j,z,.25,color=color)
            a.text(0,1-j+.23,label+'    '+('two' if z>1 else 'one'),fontsize=10)
            a.text(z+.045,1-j,f'{z:.2f}',va='center',fontsize=10)
        a.set(xlim=(0,2.17),ylim=(-.44,1.6),xticks=[0,1,2],yticks=[])
        a.spines['left'].set_visible(False)
    fig.legend(handles=[Line2D([],[],color='#006B9C',ls='',marker='+',markersize=10,mew=2,label='True center'),
                        Line2D([],[],color='#DAA600',ls='',marker='o',fillstyle='none',markersize=9,mew=2,label='Proposed center'),
                        Line2D([],[],color=NAVY,ls='--',label='Decision threshold')],
               frameon=False,ncol=3,loc='lower center')
    return fig


def outcomes():
    with (data/'summary.csv').open() as f:
        table = {(r['split'],r['method'],r['group']):r for r in csv.DictReader(f)}
    with (data/'paired.csv').open() as f:
        intervals = {(r['split'],r['baseline'],r['metric']):r for r in csv.DictReader(f)}
    fig,axes = plt.subplots(2,2,figsize=(9.2,6.6))
    fig.subplots_adjust(left=.112,right=.975,bottom=.105,top=.88,hspace=.56,wspace=.34)
    a,b,c,d = axes.flat
    splits = ['standard','stress','direct']
    pretty = ['Standard','Stress','Direct']
    for ax in axes.flat:
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#D8E0E5',lw=.7)
    for i,(m,n,color,marker) in enumerate([('frozen','Original gain',NAVY,'^'),('gain','Recalibrated gain',RUST,'s'),
                                         ('projected','Projected evidence',TEAL,'o')]):
        for ax,g,t in [(a,'pair','exact1'),(b,'single','over')]:
            y = [100*int(table[s,m,g][t])/int(table[s,m,g]['frames']) for s in splits]
            ax.plot(np.arange(3)+.16*(i-1),y,ls='',color=color,marker=marker,ms=7,label=n)
            ax.set(xticks=range(3),xticklabels=pretty,xlim=(-.44,2.44))
            ax.yaxis.set_major_formatter(PercentFormatter(100))
    a.set_ylim(40,101)
    b.set_ylim(-2,35)
    fig.legend(*a.get_legend_handles_labels(),loc='upper center',ncol=3,frameon=False)
    for j,s in enumerate(splits):
        r = intervals[s,'gain','pair_exact1']
        v,l,h = (float(r[k]) for k in ('delta_pp','low','high'))
        c.errorbar(j,v,yerr=[[v-l],[h-v]],capsize=4,fmt='o',color=TEAL,lw=2)
    c.axhline(0,ls='--',lw=1,color=NAVY)
    c.set(xticks=range(3),xticklabels=pretty,xlim=(-.45,2.45),ylabel='Difference (percentage points)')
    x = np.arange(3)
    cap = np.array([int(table[s,'projected','pair']['cap']) for s in splits])
    frames = np.array([int(table[s,'projected','pair']['frames']) for s in splits])
    ok = np.array([int(table[s,'projected','pair']['exact1']) for s in splits])
    d.bar(x,100*(frames-cap)/frames,color='#536C84',width=.56,label='No accurate proposal')
    d.bar(x,100*(cap-ok)/frames,bottom=100*(frames-cap)/frames,color='#E6A452',width=.56,label='Accurate but rejected')
    d.set(xticks=x,xticklabels=pretty,ylim=(0,65))
    d.yaxis.set_major_formatter(PercentFormatter(100))
    d.legend(frameon=False,fontsize=8.5,loc='upper center')
    for ax,t in zip(axes.flat,['a   Both centers within 1 px','b   Single rings split into two',
                               'c   Paired gain over recalibration','d   Sources of double-ring failure']):
        ax.set_title(t,loc='left',fontsize=11,pad=9)
    return fig


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('images',type=Path)
    args = p.parse_args()
    examples(args.images).savefig(data/'examples.png',dpi=200)
    outcomes().savefig(data/'outcomes.png',dpi=200)
