"""Independent Euclidean matching check and illustration of the C comparison."""
import csv
import gzip
import json
from collections import Counter
from math import dist
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent
DATA = ROOT/'results'


def breakdown(table):
    ref = table['cap6','pair']
    totals = [Counter(),Counter()]
    with gzip.open(DATA/'confirm.jsonl.gz','rt') as f:
        for r in map(json.loads,f):
            p = r['pred']
            a,b = p['single'],p['double']
            n = len(r['xy'])
            for i,key in enumerate(['gain','projected']):
                if (not a or a[0]<=.06) and (not b or b[0]<=.12):
                    count = 0
                elif not b:
                    count = 1
                else:
                    assert a
                    score = b[0]-a[0] if i==0 else p['projected']
                    count = 1+int(score>float(ref[key+'_cut']))
                if n==2:
                    c = totals[i]
                    if count!=2:
                        c['under']+=1
                    else:
                        d = min(max(dist(x,y) for x,y in zip(r['xy'],q))
                                for q in [b[1],b[1][::-1]])
                        c['correct' if d<=1 else 'outside']+=1
                elif n==1:
                    totals[i]['split']+=int(count==2)
                else:
                    assert count==0
    parts = []
    for t,key in zip(totals,['gain','projected']):
        assert t['correct']==int(ref[key]) and t['split']==int(table['cap6','split'][key])
        parts.append([t[k] for k in ['correct','outside','under']])
        assert sum(parts[-1])==1152
    return parts


def build():
    with (DATA/'confirmation.csv').open() as f:
        table = {(r['rule'],r['group']):r for r in csv.DictReader(f)}
    parts = breakdown(table)
    ink,teal,orange,pale = '#162f44','#007970','#c25327','#dce5ec'
    fonts = {f.name for f in mpl.font_manager.fontManager.ttflist}
    mpl.rcParams.update({'font.family':[n for n in ('Noto Sans CJK SC','Noto Sans CJK JP','DejaVu Sans') if n in fonts],
                         'font.size':11,'axes.unicode_minus':False,'text.color':ink,
                         'axes.labelcolor':ink,'axes.edgecolor':'#93aabd','xtick.color':ink,'ytick.color':ink,
                         'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False})
    fig,(a,b)=plt.subplots(1,2,figsize=(9.4,3.32),gridspec_kw={'width_ratios':[1,1]})
    fig.subplots_adjust(left=.052,right=.985,top=.835,bottom=.245,wspace=.39)
    a.set_title('a   全部双环的判别结果',loc='left',fontweight='bold',fontsize=12,pad=10)
    for i,vals in enumerate(parts):
        x=0
        for j,(v,col) in enumerate(zip(vals,[teal,orange,pale])):
            a.barh(i,v,left=x,color=col,height=.45)
            a.text(x+v/2,i,str(v),ha='center',va='center',fontsize=9.6,weight='bold',
                   color=ink if j==2 else 'white')
            x+=v
    a.set(yticks=[0,1],yticklabels=['增益','投影'],xlim=(0,1152),ylim=(1.55,-.55),xticks=[])
    a.spines['bottom'].set_visible(False)
    a.legend(handles=[Patch(color=c,label=t) for c,t in zip([teal,orange,pale],
             ['完整定位','坐标超差','少报'])],loc='upper center',bbox_to_anchor=(.5,.03),
             ncol=3,frameon=False,fontsize=10.5,handlelength=1,columnspacing=1.2)
    b.set_title('b   投影相对增益的改善幅度',loc='left',fontweight='bold',fontsize=12,pad=10)
    b.axvline(0,ls='--',lw=1,color='#81919e')
    for i,g in enumerate(['pair','smooth','texture','inside','edge','gap6']):
        r=table['cap6',g]
        v,lo,hi = [float(r[k]) for k in ('delta_pp','low','high')]
        if i==0:
            b.axhspan(-.42,.42,color='#eff4f7',zorder=0)
        b.errorbar(v,i,xerr=[[v-lo],[hi-v]],fmt='D' if i==0 else 'o',
                   lw=1.55,ms=5.7,capsize=3,color=teal if i==0 else '#285987')
        b.text(45,i,f'{v:.2f}',ha='right',va='center',fontsize=10.5,weight='bold' if i==0 else 'normal')
    b.set(yticks=range(6),yticklabels=['全部','平滑背景','条纹背景','内部视窗','边缘视窗','间距 6 px'],
          xticks=[0,10,20,30,40],xlim=(-1,46),ylim=(5.5,-.6),xlabel='完整定位率差值（百分点）')
    for ax in (a,b):
        ax.tick_params(length=0,pad=5)
    fig.savefig(ROOT/'zh/confirmation.png',dpi=300,bbox_inches='tight',pad_inches=.06)
    print(parts)


if __name__=='__main__':
    build()
