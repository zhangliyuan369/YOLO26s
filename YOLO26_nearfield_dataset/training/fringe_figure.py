"""Plot only archived numerical data for the journal discussion."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parent/'dense_v7'


def csv_rows(path):
    with path.open() as file:
        return list(csv.DictReader(file))


def plot():
    table = {(r['split'],r['method'],r['group']):r for r in csv_rows(ROOT/'results/summary.csv')}
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,
                         'axes.edgecolor':'#88939D','text.color':'#1D3045','axes.labelcolor':'#1D3045',
                         'xtick.color':'#364E60','ytick.color':'#364E60','axes.titleweight':'bold'})
    fig, ax = plt.subplots(2,2, figsize=(9,6.6))
    fig.subplots_adjust(left=.09,right=.98,top=.91,bottom=.09,hspace=.53,wspace=.29)
    methods = [('heat','CNN heatmap','#8D5AA0','s'),('notch','Fourier + fit','#D37428','^'),
               ('restore','CNN + V6','#627884','D'),('joint','CNN + model selection','#007B79','o')]
    gaps = [6,8,10,12]
    for i, (split, title) in enumerate([('test','a   Fixed texture'),('stress','b   Combined perturbations')]):
        a = ax[0,i]
        for key,name,color,marker in methods:
            rows = [table[split,key,'gap'+str(g)] for g in gaps]
            y = [100*int(r['exact1'])/int(r['frames']) for r in rows]
            a.plot(gaps,y,marker=marker,label=name,color=color,lw=1.8,ms=4.7)
        a.set_title(title, loc='left',fontsize=11,pad=9)
        a.set(xticks=gaps,xlabel='True center separation (px)',ylim=(-3,103),yticks=[0,25,50,75,100])
        a.yaxis.set_major_formatter(PercentFormatter(100))
        a.grid(axis='y',alpha=.24)
    ax[0,0].set_ylabel('Both centers within 1 px')
    fig.legend(*ax[0,0].get_legend_handles_labels(),loc='upper center',ncol=4,frameon=False)
    a = ax[1,0]
    labels = ['Ideal','Camera','CNN output']
    rows = csv_rows(ROOT/'results/modes.csv')
    for index, (stage,color) in enumerate(zip(('clean','camera','cnn'),('#627884','#D37428','#007B79'))):
        vals = [float(r['E4'])/(float(r['E2'])+float(r['E4'])) for r in rows
                if r['stage']==stage and r['offset']=='0']
        pair = np.array(vals).reshape(-1,2)
        rates = (pair[:,1]>pair[:,0]).reshape(-1,4).sum(0)
        a.bar(np.arange(4)+(index-1)*.25, rates, .23,label=labels[index],color=color)
    a.set(xticks=np.arange(4),xticklabels=gaps,xlabel='Matched case separation (px)',
          ylabel='Pairs with higher fourth-order share',yticks=[0,6,12,18,24],ylim=(0,30))
    a.legend(frameon=False,loc='upper center',ncol=3,fontsize=8)
    a.set_title('c   Angular contrast at the true midpoint',loc='left',fontsize=11,pad=9)
    a = ax[1,1]
    protocol = json.loads((ROOT/'transfer/protocol.json').read_text())
    data = csv_rows(ROOT/'transfer/direct.csv')
    truth = np.array([1+int(r['state']=='WW') for r in data])
    for i,key in enumerate(('count','gain','camera2','net2','net4ratio')):
        x = np.array([float(r[key]) for r in data])
        if key!='count':
            _,s,t = protocol['thresholds'][key]
            x = 1+(s*x>s*t)
        n = int((x==truth).sum())
        a.barh(4-i,n,color='#007B79' if i<2 else '#627884',height=.62)
        a.text(n+2,4-i,str(n),va='center',fontsize=9)
    a.set(yticks=range(5),yticklabels=['CNN ratio','CNN E₂','Camera E₂','Fit gain','Joint count'],
          xlabel='Correct counts out of 128',xlim=(0,128),xticks=[0,32,64,96,128])
    a.set_title('d   Direct integration, blind counts',loc='left',fontsize=11,pad=9)
    fig.savefig(ROOT/'results/figure.png',dpi=190,facecolor='white')


if __name__=='__main__':
    plot()
