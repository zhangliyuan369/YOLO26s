"""Manuscript panels from the captured intensities and frozen records."""
import argparse
import csv
import hashlib
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np

from disk_rule import ROOT,choose,CUTS
from fringe_fit import maps
from fringe_net import load
from paired_refit import WEIGHTS,spectral
from refine_first import weight,strength
from tangent_rule import records

INK,TEAL,RUST,GRAY='#17334A','#007972','#B44718','#577592'
plt.rcParams.update({'font.size':10,'axes.titleweight':'bold','axes.spines.top':False,
    'axes.spines.right':False,'axes.edgecolor':'#99ABB8','text.color':INK,'axes.labelcolor':INK,
    'xtick.color':INK,'ytick.color':INK,'pdf.fonttype':42,'svg.fonttype':'none'})


def example(data):
    net=load(WEIGHTS[871001])
    fig,axes=plt.subplots(2,3,figsize=(9.7,6.25))
    rows=records(ROOT/'results/test_871001.jsonl.gz')
    for i,region in enumerate(['inside','edge']):
        r=next(r for r in rows if r['file']==f'931030_CW_6_texture_{region}.png')
        im=cv2.imread(str(data/'test'/r['file']),0)
        assert hashlib.sha256(im.tobytes()).hexdigest()==r['pixels']
        f,_=maps(net,im)
        p=r['pred']
        q=np.array(choose(p,'after_gain',{}))
        xy=np.array(r['xy'])
        g=p['double'][0]-p['single'][0]
        a=weight(strength(im),np.linalg.norm(np.diff(p['double'][1],axis=0)))
        blend=(1-a)*f+a*spectral(im)
        err=np.linalg.norm(xy[:,None]-q,axis=2)
        maxerr=min(max(err.diagonal()),max(err[::-1].diagonal()))
        x0=100 if i==0 else 228
        y0=118
        for j,(z,name) in enumerate([(im,'Camera intensity'),(f,'Restored contrast'),(blend,'Refit and centers')]):
            ax=axes[i,j]
            patch=z[y0:y0+28,x0:x0+28]
            ax.imshow(patch,extent=(x0,x0+28,y0+28,y0),interpolation='nearest',cmap='gray',
                      vmin=98 if j==0 else -.23,vmax=186 if j==0 else .23)
            if j==0:
                ax.plot([x0+2,x0+7],[y0+25]*2,lw=2,color='white')
                ax.text(x0+4.5,y0+24,'5 px',ha='center',color='white',fontsize=9)
                ax.set_ylabel('Interior' if i==0 else 'Right edge',weight='bold')
            if j==2:
                ax.scatter(*xy.T,marker='+',s=130,lw=1.9,color='#FFDE45')
                ax.scatter(*q.T,marker='o',s=115,lw=1.7,edgecolor='#28EBFF',facecolor='none')
                ax.set_xlabel(f'Largest error   {maxerr:.2f} px')
            if j==1:
                ax.set_xlabel(f'Gain   {g:.3f}      Score   {g*max(0,p["late"]):.3f}')
            ax.set(xticks=[],yticks=[])
            ax.set_title(chr(97+i*3+j)+'   '+name,loc='left',pad=6,fontsize=11)
    fig.subplots_adjust(left=.06,right=.98,bottom=.12,top=.94,hspace=.36,wspace=.08)
    fig.legend(handles=[Line2D([],[],ls='',marker=m,mec=c,mfc='none',mew=1.7,ms=9,label=l)
                        for m,c,l in [('+','#BF8D00','True center'),('o','#0096AE','Predicted center')]],
               loc='lower center',ncol=2,frameon=False)
    return fig


def results():
    def read(name):
        with (ROOT/'results'/name).open() as f:
            return list(csv.DictReader(f))
    s={(r['method'],r['group']):r for r in read('summary.csv') if r['net']=='871001' and r['split']=='test'}
    s.update({('spectral',r['group']):r for r in read('optical.csv')})
    def pct(method,g):
        row=s[method,g]
        return 100*int(row['exact1'])/int(row['frames'])
    fig,axes=plt.subplots(2,2,figsize=(11,7.6))
    fig.subplots_adjust(left=.145,right=.97,bottom=.09,top=.93,wspace=.40,hspace=.56)
    a,b,c,d=axes.ravel()
    labels=['Heatmap','Fourier + fit','Restored + fit','No network','Hybrid']
    for i,m in enumerate(['heat','optics','restored','spectral','after_gain']):
        v=[pct(m,g) for g in ['single','pair']]
        a.plot(v,[i,i],color='#B7C7D1',zorder=1)
        for j,(name,mark,col) in enumerate([('Single','s',GRAY),('Pair','o',TEAL)]):
            a.scatter(v[j],i,s=43,color=col,marker=mark,label=name if not i else None,zorder=2)
    a.set(xlim=(0,100),ylim=(4.6,-1.3),yticks=range(5),yticklabels=labels,xlabel='Complete localization within 1 px')
    a.xaxis.set_major_formatter(PercentFormatter(100))
    a.legend(loc='upper center',frameon=False,ncol=2,fontsize=9)
    a.set_title('a   Single and paired sources',loc='left',pad=10)
    methods=['v10','gain','after','after_gain','early_joint']
    names=['No rescue','Gain','Projection','Product','Pre-refit triple']
    for i,m in enumerate(methods):
        count=int(s[m,'texture']['exact1'])
        col=TEAL if m=='after_gain' else GRAY
        b.scatter(count,i,s=52,color=col)
        b.text(count+2,i,str(count),va='center',fontsize=9)
    b.set(yticks=range(5),yticklabels=names,xlim=(320,402),ylim=(4.6,-.65),
          xlabel='Complete pairs on textured images (of 576)')
    b.set_title('b   Rechecking rejected centers',loc='left',pad=10)
    for j,m in enumerate(['v10','after_gain']):
        vals=[pct(m,'ratio'+str(v)) for v in [.3,.45,.6]]
        bars=c.bar(np.arange(3)+.34*(j-.5),vals,.32,color=[GRAY,TEAL][j],label=['No rescue','Product'][j])
        c.bar_label(bars,fmt='%.1f',fontsize=9,padding=2)
    c.set(ylim=(0,119),yticks=range(0,101,20),xticks=[0,1,2],xticklabels=['0.30','0.45','0.60'],
          ylabel='Complete pairs',xlabel='Perturbation amplitude ratio')
    c.legend(ncol=2,loc='upper center',frameon=False,fontsize=9)
    c.yaxis.set_major_formatter(PercentFormatter(100))
    c.set_title('c   Dependence on relative amplitude',loc='left',pad=10)
    tests={(r['net'],r['control']):r for r in read('paired.csv') if r['group']=='pair'}
    for j,(m,label,col) in enumerate([('gain','Gain',TEAL),('after','Projection',GRAY),('early_joint','Pre-refit triple',RUST)]):
        for i,n in enumerate(['871001','871002','871003','mean']):
            row=tests[n,m]
            v,lo,hi=[float(row[k]) for k in ('delta_pp','low','high')]
            d.errorbar(v,i+(j-1)*.23,xerr=[[v-lo],[hi-v]],color=col,capsize=2.8,
                       marker='o' if i<3 else 'D',ms=4.5,label=label if not i else None)
    d.axvline(0,color=INK,ls='--',lw=.9)
    d.set(yticks=range(4),yticklabels=['871001','871002','871003','Mean'],ylim=(3.65,-1.10),
          xlabel='Product minus control (percentage points)')
    d.legend(frameon=False,ncol=3,loc='upper center',fontsize=8,columnspacing=1,handlelength=1.1)
    d.set_title('d   Paired changes and 95% intervals',loc='left',pad=10)
    for ax in axes.flat:
        ax.grid(axis='y' if ax==c else 'x',color='#E2E9EE',lw=.7)
        ax.set_axisbelow(True)
        ax.tick_params(length=0,pad=5)
    return fig


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path)
    p.add_argument('folder',type=Path)
    p.add_argument('--format',choices=['png','pdf'],default='png')
    args=p.parse_args()
    args.folder.mkdir(exist_ok=True,parents=True)
    for k,fig in [('example',example(args.data)),('outcomes',results())]:
        fig.savefig(args.folder/f'{k}.{args.format}',dpi=200,bbox_inches='tight')
