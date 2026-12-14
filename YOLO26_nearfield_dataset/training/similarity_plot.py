"""Rebuild the V8 figure from the two audited tables."""
import csv

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from similarity_audit import ROOT


def figure():
    with (ROOT/'summary.csv').open() as f:
        rows = {(r['split'],r['scenario'],r['method'],r['group']):r for r in csv.DictReader(f)}
    with (ROOT/'contrasts.csv').open() as f:
        diff = {r['contrast']:r for r in csv.DictReader(f)}

    def rate(split, method, group, case='frozen'):
        r = rows[split,case,method,group]
        return 100*int(r['exact1'])/int(r['frames'])

    text = '#203544'
    colors = ['#007971','#ba521e']
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,
                         'axes.edgecolor':'#83929b','text.color':text,'axes.labelcolor':text,
                         'xtick.color':text,'ytick.color':text,'axes.titleweight':'bold'})
    fig, axes = plt.subplots(2,2,figsize=(9.2,6.45))
    fig.subplots_adjust(top=.89,bottom=.105,left=.092,right=.963,wspace=.30,hspace=.53)
    for a in axes.flat:
        a.set_axisbelow(True)
        a.grid(axis='y',alpha=.2)
    a,b,c,d = axes.flat
    for idx, (method,name) in enumerate([('joint','CNN restoration'),('notch','Fourier filtering')]):
        col = colors[idx]
        gaps = [6,8,10,12]
        a.plot(gaps,[rate('repeat',method,'d'+str(g)) for g in gaps],marker='os'[idx],lw=2,color=col,label=name)
        xs = np.arange(2)+(idx-.5)*.36
        vals = [rate('repeat',method,'near',case) for case in ['frozen','known2']]
        b.bar(xs,vals,color=col,width=.34)
        for x,y in zip(xs,vals):
            b.text(x,y+2,f'{round(y*.96)}/96',ha='center',size=8)
        for amp,style in [(.45,'--'),(1.,'-')]:
            h = [rate('factor',method,f'ratio{amp}_angle{p}') for p in (-60,0,60)]
            c.plot([-60,0,60],h,color=col,ls=style,marker='os'[idx],lw=1.9)
        for j,metric in enumerate(('exact1','scaled')):
            r = diff[method+'_similarity_'+metric]
            v,lo,hi = (float(r[key]) for key in ['diff_pp','low','high'])
            d.errorbar(j+.16*(idx-.5),v,yerr=[[v-lo],[hi-v]],fmt='os'[idx],color=col,capsize=4,lw=1.8)
    for p in (a,b,c):
        p.set(ylim=(0,105),yticks=range(0,101,25),ylabel='Complete localization')
        p.yaxis.set_major_formatter(PercentFormatter(100))
    a.set(xticks=gaps,xlabel='Separation (px)')
    b.set(xticks=[0,1],xticklabels=['Unknown count','Two required'],xlabel='6 and 8 px combined')
    c.set(xticks=[-60,0,60],xlabel='Relative perturbation phase (degrees)')
    d.set(xticks=[0,1],xticklabels=['Fixed tolerance','Scaled tolerance'],ylabel='8 px minus 10 px (pp)',
          xlabel='Matched normalized separation',xlim=(-.55,1.55))
    d.axhline(0,color='#526174',ls=':',lw=1.2)
    for ax,title in zip(axes.flat,['a   Frozen pipelines','b   Known-count diagnostic',
                                  'c   Amplitude and phase','d   Scale contrast with 95% intervals']):
        ax.set_title(title,loc='left',pad=9,fontsize=11)
    lines,labels = a.get_legend_handles_labels()
    for style,tag in [('-','Amplitude ratio 1.00 (c)'),('--','Amplitude ratio 0.45 (c)')]:
        lines.append(plt.Line2D([],[],ls=style,color='#526174'))
        labels.append(tag)
    fig.legend(lines,labels,loc='upper center',ncol=4,frameon=False,fontsize=8.5)
    return fig


if __name__=='__main__':
    figure().savefig(ROOT/'spacing.png',dpi=190)
