"""Generate paired examples from stored seed IDs and plot point-level effects."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from scipy.ndimage import map_coordinates
from evaluate import ROOT,rows,score,choose,thresholds,match
from paired import frames
import csv
INK='#172e40'; A='#b64b20'; B='#006f75'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.3,'text.color':INK,'axes.labelcolor':INK,'axes.edgecolor':INK,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.75,'xtick.color':INK,'ytick.color':INK,'xtick.major.width':.7,'ytick.major.width':.7,'xtick.major.size':3,'ytick.major.size':3})
def examples():
    rr=rows(ROOT/'pairs.jsonl.gz')
    fig,ax=plt.subplots(2,3,figsize=(6.48,3.48),gridspec_kw={'width_ratios':[1,1,1.75]})
    fig.subplots_adjust(left=.076,right=.98,bottom=.165,top=.89,hspace=.075,wspace=.105)
    for j,(seed,tag,bg) in enumerate([(946009,'C','texture'),(946036,'P','smooth')]):
        keep=lambda x:x['seed']==seed and x['group']==tag and x['bg']==bg and x['window']=='inside'
        items=[(r,a) for r,a in frames(seed) if keep(r)]
        scene=[r for r in rr if keep(r)]
        xy=np.array(scene[1]['truth'])
        origin=xy.mean(axis=0)
        u=(xy[1]-xy[0])/6

        trace=ax[j,2]
        box=trace.get_position()
        trace.set_position([box.x0+.057,box.y0+.019,box.width-.066,box.height-.045])
        trace.set_xlim(-15,21);trace.set_ylim(97,189)
        trace.set_yticks([110,140,170]);trace.set_xticks([-12,-6,0,6,12,18])
        trace.set_ylabel('Gray level',labelpad=2)
        for q in [0,6]:trace.axvline(q,lw=.8,c='#74899a',ls=(0,(2,2)))
        for i,((r,a),s) in enumerate(zip(items,scene,strict=True)):
            assert r['pixels']==s['pixels']
            sub=ax[j,i]
            ix,iy=np.floor(origin).astype(int)
            sub.imshow(a[iy-24:iy+24,ix-24:ix+24],cmap='gray',vmin=93,vmax=191,interpolation='nearest',extent=(ix-24,ix+24,iy+24,iy-24))
            for pt in xy[:i+1]:
                x,y=pt
                sub.scatter(x,y,s=22,facecolor='none',edgecolor='#15191d',lw=1.9)
                sub.scatter(x,y,s=22,facecolor='none',edgecolor='#ffda49',lw=.95)
            if i==0:
                sub.plot([ix-21,ix-11],[iy+20]*2,lw=2.5,color='black',solid_capstyle='butt')
                sub.plot([ix-21,ix-11],[iy+20]*2,lw=1.6,color='white',solid_capstyle='butt')
                sub.text(-.09,.5,['Mixed','Phase only'][j],transform=sub.transAxes,va='center',ha='center',rotation=90,fontsize=8.5)
            sub.set_axis_off()
            t=np.linspace(-15,21,361)
            line=xy[0]+t[:,None]*u
            value=map_coordinates(a.astype(float),(line-.5).T[::-1],order=1)
            trace.plot(t,value,c=[A,B][i],lw=1.2,ls=['--','-'][i])
            print(seed,i+1,[len(choose(s['pred'],m,thresholds())) for m in ['gain','projected']],xy.tolist())
        if j:trace.set_xlabel('Distance along the two centers (pixel)',labelpad=1)
        else:trace.tick_params(labelbottom=False)
    for sub,label in zip(ax[0],['(a)  One defect','(b)  Two defects','(c)  Intensity profiles']):
        sub.set_title(label,fontsize=8.6,pad=(9 if sub==ax[0,2] else 5),weight='bold')
    fig.legend(handles=[Line2D([],[],c=A,lw=1.3,ls='--'),Line2D([],[],c=B,lw=1.3)],labels=['One defect','Two defects'],loc='lower left',bbox_to_anchor=(.07,.004),frameon=False,fontsize=8.1,ncol=2,columnspacing=1.3)
    fig.savefig(ROOT/'pairs.png',dpi=640)
def outcome():
    with (ROOT/'success.csv').open() as f:tbl=list(csv.DictReader(f))
    fig,axes=plt.subplots(1,2,figsize=(6.45,2.82),gridspec_kw={'width_ratios':[1.06,1]})
    fig.subplots_adjust(left=.161,right=.95,bottom=.203,top=.82,wspace=.58)
    a,b=axes
    for sub in axes:
        sub.spines['left'].set_visible(False)
        sub.tick_params(axis='y',length=0,pad=4)
        sub.grid(axis='x',color='#dce3e8',lw=.5)
        sub.set_axisbelow(True)
        sub.set_ylim(-.63,5.63)
    a.set_yticks(range(6),['Edge','Interior','Fringes','Smooth','Phase only','Mixed'])
    b.set_yticks(range(6),['']*6)
    a.set_xlim(0,100);b.set_xlim(-4,61)
    a.set_xlabel('Both images correct (%)');b.set_xlabel('Difference (percentage points)')
    a.set_xticks([0,25,50,75,100]);b.set_xticks([0,15,30,45,60])
    for s,y in zip(['edge','inside','texture','smooth','P','C'],range(6)):
        v,w=[q for q in tbl if q['subset']==s and q['method'] in ('gain','projected')]
        x=[int(r['both_correct'])/int(r['pairs'])*100 for r in [v,w]]
        a.plot(x,[y,y],c='#9aa8b4',lw=1.2,zorder=2)
        for j,(xx,c) in enumerate(zip(x,[A,B])):
            a.scatter(xx,y,c=c,marker=['s','o'][j],s=20,zorder=3)
            a.text(xx+(-4 if j==0 else 4),y,'%.1f'%xx,va='center',ha='right' if j==0 else 'left',size=7.2,color=c)
        lo,hi,d=[float(v[k]) for k in ['lo','hi','diff_pp']]
        b.errorbar(d,y,xerr=[[d-lo],[hi-d]],fmt='o',color=INK,capsize=2.1,lw=1.05,ms=3.7)
        b.text(hi+2.8,y,'%.1f'%d,va='center',fontsize=7.4)
    for sub in (a,b):
        for yy in [1.5,3.5]:sub.axhline(yy,color='#b9c4cb',lw=.65,ls=':')
    b.axvline(0,color='#778592',lw=.8)
    a.set_title('(a)  Paired success',weight='bold',fontsize=9,pad=16)
    b.set_title('(b)  Projection minus gain',weight='bold',fontsize=9,pad=16)
    a.legend(handles=[Line2D([],[],c=A,marker='s',ms=4,ls=''),Line2D([],[],c=B,marker='o',ms=4,ls='')],labels=['Gain','Projection'],ncol=2,frameon=False,fontsize=7.4,loc='upper center',bbox_to_anchor=(.47,1.113),handletextpad=.2,columnspacing=1.2)
    fig.savefig(ROOT/'effects.png',dpi=640)
if __name__=='__main__':examples();outcome()
