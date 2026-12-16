"""Chinese figures. Run in training with python dense_v12/figures_zh.py."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image
from scipy.interpolate import griddata

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from disk_camera import save
from tangent_rule import records
from tangent_control import tangent, observation, highpass, residualize, OFF
from wide_fit import elliptic_field

DATA = ROOT/'results'
OUT = ROOT/'zh'
OUT.mkdir(exist_ok=True)
INK,BLUE,TEAL,RED = '#172d40','#275c90','#007f79','#b94927'
mpl.rcParams.update({'font.family':[f for f in ['Noto Sans CJK SC','Noto Sans CJK JP','DejaVu Sans'] if f in {t.name for t in mpl.font_manager.fontManager.ttflist}],
                     'font.size':11,'text.color':INK,'axes.labelcolor':INK,'axes.titleweight':'bold',
                     'xtick.color':INK,'ytick.color':INK,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.edgecolor':'#adbec8','axes.linewidth':.75,'axes.unicode_minus':False})
def finish(fig,name):
    fig.savefig(OUT/(name+'.png'),dpi=320,bbox_inches='tight',pad_inches=.055,facecolor='white')
    plt.close(fig)

def frame(ax,z,extent,cmap,limits):
    ax.imshow(z,cmap=cmap,extent=extent,interpolation='nearest',vmin=limits[0],vmax=limits[1])
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

def bar(ax,x,y,n):
    ax.plot([x,x+n],[y,y],lw=2.5,color='white',solid_capstyle='butt')
    ax.text(x+n/2,y-1.4*n/10,f'{n} px',ha='center',va='bottom',color='white',fontsize=10)

def exposures():
    rows = {r['file']:r for r in records(DATA/'test_871001.jsonl.gz') if r['seed']==931030}
    with tempfile.TemporaryDirectory() as tmp:
        save((Path(tmp),931030))
        for name,r in rows.items():
            im = np.asarray(Image.open(Path(tmp)/name))
            assert hashlib.sha256(im.tobytes()).hexdigest()==r['pixels']
            r['im']=im
    fig,axes=plt.subplots(1,3,figsize=(8.6,3.0))
    fig.subplots_adjust(left=.015,right=.985,bottom=.04,top=.88,wspace=.07)
    for ax,key,title in zip(axes,['C_0_smooth','CW_6_smooth','CW_6_texture'],
                             ['a   单环 · 平滑背景','b   双环 · 间距 6 px','c   双环 · 叠加条纹']):
        r=rows[f'931030_{key}_inside.png']
        frame(ax,r['im'][84:180,72:168],[-48,48,48,-48],'gray',(93,191))
        bar(ax,-43,43,20)
        ax.set_title(title,loc='left',pad=7,fontsize=12)
    finish(fig,'camera')

    fig,axes=plt.subplots(1,3,figsize=(8.6,3.2))
    fig.subplots_adjust(left=.015,right=.985,bottom=.175,top=.90,wspace=.07)
    ax=axes[0]
    im=rows['931030_CW_6_texture_inside.png']['im']
    frame(ax,im[84:180,72:168],[-48,48,48,-48],'gray',(93,191))
    ax.plot([8,8],[-48,48],lw=1.4,ls='--',color='#ffd454')
    ax.add_patch(Rectangle((-12,-10),20,20,fill=False,ec='white',lw=1.25))
    ax.set_title('a   同次曝光的局部区域',loc='left',fontsize=11.8)
    bar(ax,-43,43,20)
    colors=['#ffe157','#00e5ff']
    for j,(ax,region,title) in enumerate(zip(axes[1:],['inside','edge'],['b   内部视窗','c   右缘视窗'])):
        r=rows[f'931030_CW_6_texture_{region}.png']
        x0=108+128*j
        patch=r['im'][122:142,x0:x0+20]
        assert np.array_equal(patch,im[122:142,108:128])
        frame(ax,patch,[0,20,20,0],'gray',(93,191))
        p=r['pred']
        assert p['projected']<.324319 and (p['double'][0]-p['single'][0])*p['late']>.03057
        a,b=[np.array(u)-[x0,122] for u in (r['xy'],p['adaptive'])]
        err=min(np.linalg.norm(a-q,axis=1).max() for q in (b,b[::-1]))
        ax.scatter(*a.T,marker='+',lw=2.1,s=160,color=colors[0])
        ax.scatter(*b.T,marker='o',lw=1.8,s=166,edgecolor=colors[1],facecolor='none')
        ax.set_title(f'{title}  |  {err:.2f} px',loc='left',fontsize=11.8)
        bar(ax,1,18.7,4)
    fig.legend(handles=[Line2D([],[],color=c,marker=m,lw=0,markeredgewidth=2,
                markerfacecolor='none',markersize=9,label=l) for c,m,l in
                [('#b87400','+','真值环心'),('#008eaa','o','估计环心')]]+
                [Line2D([],[],color='#b87400',ls='--',label='右缘视窗边界')],
                loc='lower center',ncol=3,frameon=False,fontsize=10.5)
    finish(fig,'windows')

def mechanism():
    q=np.array([[0.,0.,-.081,.066,-3.3,.21,.09]])
    k=.022
    y,x=np.mgrid[-24:24,-24:24]
    keep=((x+y)%2==1)&((x+.5)**2+(y+.5)**2<=23**2)
    sites=np.column_stack((x[keep],y[keep]))+.5
    xy=(sites[None]+OFF[:,None,:]).reshape(-1,2)
    img,j=tangent(q,k,xy)
    base=np.log1p(img)
    J=highpass(j/(1+img[:,None]))
    axis=(np.arange(360)+.5)/360*46-23
    xx,yy=np.meshgrid(axis,axis)
    fig,ax=plt.subplots(2,3,figsize=(8.35,5.35))
    fig.subplots_adjust(left=.16,right=.91,bottom=.05,top=.88,wspace=.09,hspace=.13)
    cm=LinearSegmentedColormap.from_list('phase',['#083a67','#398bc2','#fbfbf8','#d77554','#872f24'])
    for i in range(2):
        v=q.copy()
        v[0,0]+=[.10,6][i]
        if i:
            v[:,2:4]*=.1
            v=np.vstack((q,v))
        signal=abs(elliptic_field(v,k,np.c_[xx.ravel(),yy.ravel()])[0])**2
        frame(ax[i,0],signal.reshape(xx.shape),[-23,23,23,-23],'gray',(.80,1.2))
        a=highpass((observation(v,k,xy)-base)[:,None])
        b=residualize(a,J)
        retention=np.linalg.norm(b)/np.linalg.norm(a)
        assert abs(retention-[.02992771,.93648267][i])<1e-7
        for col,d in enumerate([a,b],1):
            values=griddata(sites,d.ravel()/abs(a).max(),(xx,yy),method='linear')
            frame(ax[i,col],values,[-23,23,23,-23],cm,(-1,1))
        ax[i,0].set_ylabel(['单环偏移\n0.10 px','增加弱环\n间距 6 px'][i],rotation=0,ha='right',va='center',labelpad=10,fontsize=11.5)
        ax[i,2].text(.98,.005,f'{retention*100:.2f}%',ha='right',va='bottom',
                     transform=ax[i,2].transAxes,weight='bold',color=INK,fontsize=11)
    for a,t in zip(ax[0],['a   归一化强度','b   投影前残差','c   投影后残差']):
        a.set_title(t,fontsize=12,pad=9)
    cb=fig.colorbar(mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(-1,1),cmap=cm),
                    cax=fig.add_axes([.922,.205,.015,.53]),ticks=[-1,0,1])
    cb.outline.set_visible(False)
    cb.set_label('相对残差',fontsize=10)
    finish(fig,'projection')

def contrasts():
    labels=['全部双环','平滑背景','条纹背景','内部视窗','边缘视窗','间距 6 px']
    order=['pair','smooth','texture','inside','edge','gap6']
    fig,axes=plt.subplots(1,2,figsize=(8.8,3.65),sharey=True)
    fig.subplots_adjust(left=.14,right=.98,bottom=.205,top=.83,wspace=.22)
    for i,(ax,file,title,color) in enumerate(zip(axes,['first_decision','paired'],
            ['a   首次判别  ·  事后回放','b   被拒候选补查  ·  预设比较'],[BLUE,TEAL])):
        with (DATA/(file+'.csv')).open() as f:
            d={r['group']:r for r in csv.DictReader(f) if r['net']=='871001' and r.get('control','gain')=='gain'}
        for k,key in enumerate(order):
            v,lo,hi=[float(d[key][s]) for s in ['delta_pp','low','high']]
            if not k:
                ax.axhspan(-.44,.44,color='#edf3f6',zorder=0)
            ax.errorbar(v,k,xerr=[[v-lo],[hi-v]],color=color,capsize=3.4,ms=6.8,fmt='D' if not k else 'o',
                        lw=1.8,zorder=3)
            ax.text([43,5.4][i],k,f'{v:+.2f}' if v else '0.00',ha='right',va='center',
                    color=color,fontsize=10.7,weight='bold' if not k else 'normal')
        ax.set(xlim=[(-7,44),(-.75,5.5)][i],ylim=(5.5,-.55),yticks=range(6),yticklabels=labels,
               xticks=[[-5,0,10,20,30],[0,1,2,3,4]][i])
        ax.axvline(0,ls='--',color='#5a7281',lw=1)
        ax.set_title(title,loc='left',pad=10,fontsize=11.7)
        ax.spines['left'].set_visible(False)
        ax.tick_params(length=0,pad=6)
        ax.grid(axis='y',lw=.6,color='#e6ebee')
        ax.set_axisbelow(True)
    fig.text(.55,.01,'双环完整定位率差值（百分点）',ha='center',fontsize=11)
    finish(fig,'contrasts')

if __name__=='__main__':
    exposures()
    mechanism()
    contrasts()
