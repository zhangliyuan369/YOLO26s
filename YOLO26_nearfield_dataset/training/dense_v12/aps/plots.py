"""Generate all quantitative plates for the Acta Photonica Sinica working manuscript.
Run in the project environment with OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=1.
"""
from pathlib import Path
import sys, tempfile, hashlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.interpolate import griddata
from scipy.special import j1
from PIL import Image
from report import read,ROOT,stats,phase
sys.path.insert(0,str(ROOT.parent))
from confirmation_run import check_code, disk_camera, tangent_run
import tangent_fit as t
from fringe_fit import maps
from wide_fit import elliptic_field
import csv
HERE=ROOT
INK='#162936'; B='#166487'; T='#00796c'; R='#b34525'
CM=LinearSegmentedColormap.from_list('div',['#003863','#3480ac','#fafaf7','#df8763','#952607'])
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelcolor':INK,'axes.edgecolor':'#648291','xtick.color':INK,'ytick.color':INK,'text.color':INK,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6,'xtick.major.width':.6,'ytick.major.width':.6,'legend.frameon':False,'axes.titleweight':'bold','axes.titlesize':8.1,'mathtext.fontset':'dejavuserif'})
def done(f,n):
    f.savefig(HERE/(n+'.png'),dpi=620,facecolor='white')
    plt.close(f)
def geom():
    y,x=np.mgrid[-24:24,-24:24]
    mask=((x+y)%2==1)&((x+.5)**2+(y+.5)**2<=23**2)
    sites=np.column_stack([x[mask],y[mask]])+.5
    return sites,(sites[None]+t.OFF[:,None,:]).reshape(-1,2)
def hp(a):
    return np.tensordot(t.FILTER,a.reshape(5,-1,*a.shape[1:]),axes=1)
def mechanism():
    # Smooth Bessel function, not the search engine's interpolated lookup.
    sites,xy=geom()
    amp=-.081+.066j
    def field(s,da=1,x0=0,y0=0,w=-3.3,u=0,v=0,k=.022):
        x,y=(xy-[s+x0,y0]).T
        r=x*x+y*y
        z=np.exp(w)*(r+u*(x*x-y*y)+2*v*x*y)
        m=np.sqrt(z)
        return amp*da*(2*j1(m)/m)*np.exp(-.009*z+1j*k*r)
    def l(z):return hp(np.log(abs(1+z)**2))
    out=[]
    fig,axes=plt.subplots(1,2,figsize=(6.22,2.39))
    fig.subplots_adjust(left=.105,bottom=.21,top=.87,right=.977,wspace=.31)
    for ax,txt in zip(axes,['(a)  Residual after projection','(b)  Fraction retained']):
        ax.set_title(txt,loc='left',pad=5)
        ax.set_xlabel('Separation  $s$  (pixel)')
        ax.grid(axis='y',alpha=.22,lw=.55)
    for phi,col,mark in [(0,T,'o'),(45,R,'s'),(-45,B,'^')]:
        z=.3*np.exp(1j*np.deg2rad(phi)); b=1+z
        def mod(p):
            return l(field(0,da=b+p[2]+1j*p[3],x0=p[0],y0=p[1],w=-3.3+p[4],u=p[5],v=p[6],k=.022+p[7]))
        step=np.array([1e-5]*7+[1e-7])
        J=np.array([(mod(p)-mod(-p))/(2*h) for p,h in zip(np.diag(step),step)]).T
        ref=mod(np.zeros(8))
        base=field(0)
        x=np.geomspace(.001,3,75)
        delta=np.array([l(base+z*field(s))-ref for s in x]).T
        norm=np.linalg.norm(t.residualize(delta,J),axis=0)
        retention=norm/np.linalg.norm(delta,axis=0)
        slope=np.polyfit(np.log(x[x<=.03]),np.log(norm[x<=.03]),1)[0]
        print('phase,slope',phi,slope)
        assert abs(slope-(2 if phi==0 else 1))<.01
        for a,y in zip(axes,[norm/len(sites)**.5,retention]):
            a.plot(x,y,label=str(phi)+'°',color=col,marker=mark,ms=3.6,markevery=10,mfc='white',lw=1.2,mew=.9)
            a.set_xscale('log')
        out.extend(zip([phi]*len(x),x,norm/len(sites)**.5,retention))
    axes[0].set_yscale('log')
    axes[0].set_ylabel('RMS of projected residual')
    axes[1].set_ylabel('Norm ratio')
    axes[1].set_ylim(-.04,1.04)
    axes[0].legend(fontsize=7.2,loc='upper left',borderpad=.14,labelspacing=.25)
    axes[1].legend(fontsize=7.2,loc='upper left',borderpad=.2,labelspacing=.28)
    np.savetxt(HERE/'orders.csv',out,delimiter=',',header='phase_deg,s_px,projected_rms,ratio',comments='',fmt='%.10g')
    done(fig,'orders')
def cases():
    data={r['file']:r for r in read(ROOT.parent/'results/confirm.jsonl.gz')}
    tangent_run.initialize()
    fig,axs=plt.subplots(2,4,figsize=(6.22,3.18),gridspec_kw={'width_ratios':[1,1,1,.98]})
    fig.subplots_adjust(left=.028,right=.992,bottom=.092,top=.88,wspace=.125,hspace=.13)
    for ax,txt in zip(axs[0],['(a)  Intensity','(b)  Residual','(c)  Prediction','(d)  Score / cutoff']):
        ax.set_title(txt,loc='left',pad=6)
    for i,key in enumerate(['931104_C_0_texture_inside.png','931115_CW_6_texture_inside.png']):
        row=data[key]
        with tempfile.TemporaryDirectory() as tmp:
            disk_camera.save((Path(tmp),row['seed']))
            im=np.asarray(Image.open(Path(tmp)/key))
        assert hashlib.sha256(im.tobytes()).hexdigest()==row['pixels']
        f,_=maps(tangent_run.NET,im)
        opts,(u,v)=t.propose(f)
        s,d=[max([a for a in opts if len(a[1])==n],key=lambda r:r[0]) for n in [1,2]]
        mask=(u>=2)&(v>=2)&(u<254)&(v<254)
        sites=np.column_stack([u[mask],v[mask]])
        indices=(sites[None]+t.OFF[:,None,:]).reshape(-1,2)
        x,y=indices.T
        one,j=t.tangent(s[1],s[2],indices+.5)
        two=abs(elliptic_field(d[1],d[2],indices+.5)[0])**2
        mo=np.maximum(.15,1+one)
        r=hp(np.log(np.maximum(im[y,x].astype(float),1)/mo))
        delta=hp(np.log(np.maximum(.15,two)/mo))
        a=t.residualize(np.c_[r,delta],hp(j/mo[:,None]))
        score=t.cosine(a)
        gain=d[0]-s[0]
        assert abs(score-row['pred']['projected'])<1e-8 and abs(gain-stats(row)[3])<1e-8
        print(key,stats(row),gain/.12397426339935924,score/.25730628438065617,'raw',row['pred']['raw'])
        ax=axs[i,0]
        xx,yy=np.round(s[1][0,:2]).astype(int)
        ax.imshow(im[yy-30:yy+30,xx-30:xx+30],extent=(-30,30,30,-30),cmap='gray',vmin=88,vmax=194,interpolation='nearest')
        ax.plot([-25,-15],[24,24],lw=1.8,c='w')
        ax.text(-25,21.5,'10 px',color='w',fontsize=6.3)
        ax.text(.04,.965,['One center','Two centers'][i],fontsize=7,transform=ax.transAxes,va='top',color='w',bbox=dict(fc='#10222f',pad=1.6,ec='none',alpha=.78))
        xx,yy=np.meshgrid(np.linspace(-23,23,255),np.linspace(-23,23,255))
        for ax,val in zip(axs[i,1:3],a.T):
            z=griddata(sites+.5-s[1][0,:2],val/np.max(abs(val)),(xx,yy),method='linear')
            ax.imshow(z,vmin=-1,vmax=1,cmap=CM,interpolation='nearest')
        for ax in axs[i,:3]:ax.axis('off')
        ax=axs[i,3]
        ax.set(xlim=(0,2.0),ylim=(-.45,1.63))
        ax.set_xticks([0,1,2]);ax.set_yticks([])
        ax.spines['left'].set_visible(False)
        ax.axvline(1,ls=(0,(3,2)),color='#40566a',lw=.85)
        for y,val,lab,c in zip([1,0],[gain/.12397426339935924,score/.25730628438065617],['Gain','Projection'],[R,T]):
            ax.barh(y,val,color=c,height=.33)
            ax.text(0,y+.24,lab,fontsize=7)
            ax.text(val-.045,y,'%.2f'%val,color='white',fontweight='bold',fontsize=6.6,ha='right',va='center')
        if not i:ax.set_xticks([])
    done(fig,'cases')
def performance():
    fig,axs=plt.subplots(1,2,figsize=(6.22,2.45))
    fig.subplots_adjust(left=.116,right=.978,bottom=.223,top=.83,wspace=.47)
    for i,ax in enumerate(axs):
        rows=[r for r in phase() if r[0]==[6,12][i] and r[1]=='all']
        vals=np.array([r[-3:] for r in rows])
        ax.set(xlim=(-.2,2.18),ylim=(0,82),xticks=[0,1,2],xticklabels=['−45°','0°','45°'],yticks=[0,20,40,60,80])
        ax.set_xlabel('Relative phase')
        ax.set_ylabel('Image count (of 96)')
        ax.set_title(['(a)  6 pixels','(b)  12 pixels'][i],loc='left',pad=6)
        ax.grid(axis='y',alpha=.25)
        for j,(lab,c,m) in enumerate([('Within tolerance','#314356','s'),('Projection',T,'o'),('Gain',R,'^')]):
            v=vals[:,[0,2,1][j]]
            ax.plot(range(3),v,color=c,marker=m,mfc='white' if j==0 else c,ms=[6,3.8,4][j],lw=1.2,ls='--' if not j else '-',label=lab)
    fig.legend(*axs[0].get_legend_handles_labels(),ncol=3,fontsize=7.6,loc='upper right',bbox_to_anchor=(.995,1.009),handlelength=1.4,columnspacing=1.4)
    done(fig,'phase')

def paired():
    rows=read(HERE.parent/'results/confirm.jsonl.gz')
    fig,axs=plt.subplots(1,2,figsize=(6.22,2.68))
    fig.subplots_adjust(left=.096,right=.983,bottom=.212,top=.851,wspace=.31)
    for i,(field,ax) in enumerate(zip(['smooth','texture'],axs)):
        a=np.array([[g/.12397426339935924,p/.25730628438065617] for ok,_,_,g,p,_ in
                    map(stats,(r for r in rows if r['field']==field)) if ok])
        x,y=a.T
        print(field,len(a),x.min(),x.max(),y.min(),y.max())
        ax.set_xscale('log')
        c=np.array([T if yp>1 else R for yp in y])
        ax.axvspan(.04,1,ymin=1/3.8,ymax=1,fc='#e2f3ed')
        ax.scatter(x,y,color=c,s=5,alpha=.6,edgecolors='none')
        ax.axvline(1,ls='--',color=INK,lw=.85)
        ax.axhline(1,ls='--',color=INK,lw=.85)
        ax.set(ylim=(0,3.8),xlim=(.04,60),xlabel='Gain / cutoff',ylabel='Projection / cutoff')
        ax.set_yticks([0,1,2,3])
        ticks=[.1,1,10,50]
        ax.set_xticks(ticks,[str(k) for k in ticks])
        ax.set_title(['(a)  Smooth background','(b)  Curved fringes'][i],loc='left',pad=7)
        for xx,yy,xpos,ypos in [(0,0,.03,.05),(1,0,.965,.05),(1,1,.965,.91),(0,1,.03,.91)]:
            ax.text(xpos,ypos,str(np.count_nonzero(((a[:,0]>1)==xx)&((y>1)==yy))),transform=ax.transAxes,ha='right' if xx else 'left',va='center',color=INK,fontsize=8.8,fontweight='bold',bbox=dict(fc='white',ec='none',alpha=.88,pad=.85))
    done(fig,'paired')

if __name__=='__main__':
    check_code()
    mechanism()
    cases()
    paired()
    performance()
