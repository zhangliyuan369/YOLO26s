"""Illustrate a matched single-disk example picked after the test. No experimental images."""
import phase_check as pc
from simulate import dc, tr, infer, check_code
from summary import read, choose, ROOT
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
def draw():
    check_code()
    tr.initialize()
    rows=read('phase_check.csv.gz')
    pc.lookup={r['pixels']:r for r in read('scores.csv.gz') if r['split']=='P'}
    s=[(a,p) for a,p in zip(choose(rows,'A',['C']),choose(rows,'P',['C'])) if a['window']=='inside' and a['background']=='smooth'
       and float(a['gain'] or '-inf')<=.12397426339935924 and float(p['gain'] or '-inf')>.12397426339935924
       and float(p['projection'] or '-inf')<=.25730628438065617]
    s.sort(key=lambda t:float(t[1]['gain']))
    a,p=s[len(s)//2]
    seed=int(p['seed'])
    imgs={}
    list(pc.sample(seed,True,imgs))
    xy,origins,pars=dc.geometry(seed,'C',0)
    center=xy[0]-origins[0]
    print('picked',seed,len(s),center,pars)
    x,y=np.floor(center).astype(int)
    ims=[imgs[r['pixels']] for r in (a,p)]
    pred=[infer(tr.NET,im) for im in ims]
    print(pred)
    plt.rcParams.update({'font.size':8.,'font.family':'DejaVu Sans','axes.titleweight':'bold','text.color':'#142f3f'})
    fig,axes=plt.subplots(1,3,figsize=(6.36,2.38))
    fig.subplots_adjust(left=.02,right=.98,bottom=.14,top=.86,wspace=.09)
    for i,ax in enumerate(axes):
        im=ims[min(i,1)][y-32:y+32,x-32:x+32]
        ax.imshow(im,cmap='gray',vmin=110,vmax=175,interpolation='nearest',extent=[x-32,x+32,y+32,y-32])
        ax.axis('off')
        ax.set_title(['(a)  Amplitude disk','(b)  Phase disk','(c)  Two-center fit to (b)'][i],fontsize=8.5,pad=5)
        if i<2:
            ax.add_patch(Rectangle((x-32,y+23),24,9,color='black',alpha=.68,lw=0))
            ax.plot([x-29,x-19],[y+27.6]*2,c='white',lw=1.6,solid_capstyle='butt')
            ax.text(x-18,y+28,'10 px',color='white',va='center',fontsize=7)
        else:
            loc=np.array(pred[1]['double'][1])
            for j,(xx,yy) in enumerate(loc):
                ax.scatter(xx,yy,s=58,facecolors='none',edgecolors='#dc4c10',lw=1.25)
            ax.scatter(*center,marker='+',s=50,c='#005a76',lw=1.5)
            print('separation and errors',np.linalg.norm(loc[0]-loc[1]),np.linalg.norm(loc-center,axis=1))
    fig.text(.5,.035,'One disk in both images          +  True center          ○  Fitted center',ha='center',fontsize=8)
    fig.savefig(ROOT/'example.png',dpi=620)
if __name__=='__main__':draw()
