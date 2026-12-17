"""Trade-off across all score cutoffs. Only markers correspond to calibrated decisions."""
from summary import ROOT, read, choose, matrix
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
def make():
    raw,phase=read('scores.csv.gz'),read('phase_check.csv.gz')
    old=np.sort(matrix(choose(raw,'cal',['C','W'])),axis=0)[-7]
    new=np.sort(matrix(choose(phase,'Pcal',['C','W'])),axis=0)[-7]
    ink='#192f3e'
    colors=['#b34623','#006e77']
    plt.rcParams.update({'font.size':8.0,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':ink,'xtick.color':ink,'ytick.color':ink,'axes.labelcolor':ink,'text.color':ink,'axes.titleweight':'bold'})
    fig,ax=plt.subplots(1,2,figsize=(6.36,2.83))
    fig.subplots_adjust(left=.095,right=.975,bottom=.30,top=.86,wspace=.235)
    points={}
    for a,name,title in zip(ax,['C','P'],['(a)  Complex transmittance','(b)  Phase only']):
        t=choose(raw,name,['C','W','CW'])
        single=np.array([r['state']!='CW' for r in t])
        good=np.array([r['within1']=='1' for r in t])
        a.set_title(title,loc='left',fontsize=9.1,pad=8)
        a.set_axisbelow(True)
        a.grid(axis='y',color='#dae1e4',lw=.48)
        a.axhline(good.sum()/1152*100,color='#65737d',lw=.9,ls=(0,(3,2)))
        a.text(33,good.sum()/1152*100+2.8,'%.2f%%'%(good.sum()/1152*100),ha='right',fontsize=7,color='#52616b')
        for j,(vals,c) in enumerate(zip(matrix(t).T,colors)):
            unique,inv=np.unique(vals[np.isfinite(vals)],return_inverse=True)
            m=np.isfinite(vals)
            x=np.r_[0,np.cumsum(np.bincount(inv,weights=single[m],minlength=len(unique))[::-1])]/576*100
            y=np.r_[0,np.cumsum(np.bincount(inv,weights=good[m],minlength=len(unique))[::-1])]/1152*100
            a.plot(x,y,c=c,lw=1.2,ls=['-','-'][j])
            for cut,marker in ([(old[j],'o')] if name=='C' else [(old[j],'o'),(new[j],'s')]):
                keep=vals>cut
                xy=((keep&single).sum()/576*100,(keep&good).sum()/1152*100)
                points[name,j,marker]=xy,str((keep&good).sum())
                a.scatter(*xy,s=26,marker=marker,linewidths=1.15,
                          facecolor=(c if marker=='o' else 'white'),edgecolor=(c if marker=='s' else 'white'),zorder=5)
        a.set_xscale('function',functions=(lambda x:np.arcsinh(x/.5),lambda x:.5*np.sinh(x)))
        a.set_xlim(-.14,34)
        a.set_ylim(0,94)
        a.set_yticks(range(0,81,20));a.set_xticks([0,.5,1,2,5,10,20,30],['0','0.5','1','2','5','10','20','30'])
        a.set_xlabel('False splits among single disks (%)')
    for idx,(xx,yy) in {('C',1,'o'):(1.0,86),('C',0,'o'):(1.15,50)}.items():
        xy,label=points[idx]
        c=colors[idx[1]]
        ax[0].annotate(label,xy,xytext=(xx,yy),fontsize=7.5,color=c,arrowprops=dict(arrowstyle='-',lw=.6,color=c))
    for j,marker,dx,dy in [(1,'s',0,6),(1,'o',0,-10),(0,'o',-6,-10),(0,'s',13,-9)]:
        xy,label=points['P',j,marker]
        ax[1].annotate(label,xy,xytext=(dx,dy),textcoords='offset points',color=colors[j],ha='center',fontsize=7.5)
    ax[0].set_ylabel('Both centers within 1 pixel (%)')
    handles=[Line2D([],[],lw=1.6,color=c) for c in colors]+[Line2D([],[],lw=0,marker=m,markerfacecolor=f,markeredgecolor=ink,markersize=4.5) for m,f in [('o',ink),('s','white')]]+[Line2D([],[],lw=.9,color='#65737d',ls=(0,(3,2)))]
    fig.legend(handles,['Gain','Projection','Original cutoff','Phase recalibration','Candidate limit'],loc='lower center',ncol=5,frameon=False,handletextpad=.5,columnspacing=1.15,fontsize=7.45,bbox_to_anchor=(.51,.005))
    fig.savefig(ROOT/'tradeoff.png',dpi=620,facecolor='white')
if __name__=='__main__':make()
