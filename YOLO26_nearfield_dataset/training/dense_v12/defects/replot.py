"""Render four plates and their source data with no change to the decision rules.
Run with OMP_NUM_THREADS, OPENBLAS_NUM_THREADS and MKL_NUM_THREADS set to 1.
"""
from pathlib import Path
from itertools import permutations
import csv, sys, hashlib
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.interpolate import griddata
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib import patheffects as pe
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from evaluate import ROOT, rows, score, thresholds, choose, match
from paired import check_code, frames, tr
import tangent_fit as t
from fringe_fit import maps
from wide_fit import elliptic_field

plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','Liberation Serif','STIXGeneral'],
 'mathtext.fontset':'stix','font.size':9.5,'axes.linewidth':.65,'xtick.direction':'in','ytick.direction':'in',
 'xtick.major.size':3.3,'ytick.major.size':3.3,'xtick.major.width':.65,'ytick.major.width':.65,
 'xtick.top':True,'ytick.right':True,'legend.frameon':False,'legend.fontsize':9.4,
 'axes.labelsize':10.,'xtick.labelsize':9.2,'ytick.labelsize':9.2,'pdf.fonttype':42,'ps.fonttype':42,
 'axes.labelpad':1.5})
R='#a72b24'
K='#121212'
CM=LinearSegmentedColormap.from_list('polar',['#123b74','#427eb1','#adc6dd','#fcfcfb','#edb2a2','#c45640','#8a180f'],N=511)
CUT=thresholds()

def export(fig,num):
    for fmt in ['pdf','png']:
        fig.savefig(OUT/f'Fig{num}.{fmt}',dpi=720,facecolor='white')
    plt.close(fig)

def write(name,header,body):
    with (OUT/(name+'.csv')).open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(header.split(','))
        w.writerows(body)

def hp(a):
    return np.tensordot(t.FILTER,a.reshape(5,-1,*a.shape[1:]),axes=1)

def fields(im,row):
    """Reconstruct the four maps at the measured odd-parity sites."""
    f,_=maps(tr.NET,im)
    opts,(u,v)=t.propose(f)
    s,d=[max([a for a in opts if len(a[1])==n],key=lambda r:r[0]) for n in (1,2)]
    mask=(u>=2)&(v>=2)&(u<254)&(v<254)
    sites=np.column_stack([u[mask],v[mask]])
    x,y=(sites[None]+t.OFF[:,None,:]).reshape(-1,2).T
    xy=np.column_stack([x,y])+.5
    one,j=t.tangent(s[1],s[2],xy)
    two=abs(elliptic_field(d[1],d[2],xy)[0])**2
    mo=np.maximum(.15,1+one)
    r=hp(np.log(np.maximum(im[y,x].astype(float),1)/mo))
    delta=hp(np.log(np.maximum(.15,two)/mo))
    raw=np.c_[r,delta]
    a=t.residualize(raw,hp(j/mo[:,None]))
    vals=[t.cosine(raw),t.cosine(a),d[0]-s[0],np.linalg.norm(a[:,1])/np.linalg.norm(delta)]
    target=[score(row['pred'],m) for m in ['raw','projected','gain']]+[row['pred']['retained']]
    assert np.allclose(vals,target,rtol=0,atol=1.e-7),(vals,target)
    print(row['seed'],vals)
    return sites+.5-s[1][0,:2],np.c_[raw,a]

def get_examples():
    rec=rows(ROOT/'pairs.jsonl.gz')
    result=[]
    examples=[]
    for seed,tag,bg in [(946009,'C','texture'),(946036,'P','smooth')]:
        def select(q):
            return q['seed']==seed and q['group']==tag and q['window']=='inside' and q['bg']==bg
        un=[(r,im) for r,im in frames(seed) if select(r)]
        saved=[r for r in rec if select(r)]
        assert len(un)==len(saved)==2
        for i,((row,im),ref) in enumerate(zip(un,saved)):
            assert row['pixels']==ref['pixels']==hashlib.sha256(im.tobytes()).hexdigest()
            assert row['truth']==ref['truth'] and row['n']==ref['n']==i+1
            p=ref['pred']
            out=[seed,tag,i+1,bg,'inside',ref['pixels']]
            out.extend([len(choose(p,m,CUT)) for m in ['gain','projected']])
            out.extend([score(p,m) for m in ['gain','raw','projected']]+[p['retained']] if p['double'] else ['']*4)
            examples.append(out)
        result.append((saved,[u[1] for u in un]))
    write('examples','seed,group,true_count,background,window,roi_sha256,gain_count,projection_count,gain,raw_cosine,projected_cosine,norm_ratio_d',examples)
    return result

def first(ex):
    fig=plt.figure(figsize=(6.35,3.04))
    profiles=[]
    for j,(rec,ims) in enumerate(ex):
        true=np.array(rec[1]['truth'])
        origin=true.mean(0)
        e=(true[1]-true[0])/6
        assert np.isclose(np.linalg.norm(e),1.)
        bottom=.542-j*.425
        width=1.23/6.35
        height=1.23/3.04
        ax=fig.add_axes([.534,bottom+.018,.448,height-.045])
        dist=np.linspace(-16,22,381)
        xy=true[0]+dist[:,None]*e
        yy=[]
        for i,im in enumerate(ims):
            sub=fig.add_axes([.012+i*(width+.013),bottom,width,height])
            ix,iy=np.floor(origin).astype(int)
            sub.imshow(im[iy-24:iy+24,ix-24:ix+24],cmap='gray',vmin=93,vmax=191,
                     interpolation='nearest',extent=(ix-24,ix+24,iy+24,iy-24))
            for x,y in true[:i+1]:
                sub.add_patch(plt.Circle((x,y),1.38,ec='white',lw=.65,fill=False,
                    path_effects=[pe.Stroke(linewidth=1.15,foreground='black'),pe.Normal()]))
            sub.plot([ix-20,ix-10],[iy+20]*2,lw=1.45,color='white',solid_capstyle='butt',
                    path_effects=[pe.Stroke(linewidth=2.,foreground='black'),pe.Normal()])
            sub.text(.055,.96,'('+chr(97+3*j+i)+')',transform=sub.transAxes,ha='left',va='top',
                     color='white',fontsize=10.3,path_effects=[pe.Stroke(linewidth=.95,foreground='0.12'),pe.Normal()])
            sub.set_axis_off()
            gray=map_coordinates(im.astype(float),(xy-.5).T[::-1],order=1)
            yy.append(gray)
            ax.plot(dist,gray,c=[K,R][i],lw=1.12,ls=[(0,(4,2.1)),'solid'][i],
                    label=['One defect','Two defects'][i],zorder=4-i)
        profiles.extend([[rec[0]['seed'],round(x,1),*y] for x,*y in zip(dist,*yy)])
        print('x=6', [float(a[220]) for a in yy])
        for x in [0,6]:
            ax.axvline(x,ymax=.82,color='.4',lw=.6,ls=(0,(2,2)))
        ax.set(xlim=(-16,22),ylim=(95,199),xticks=[-12,-6,0,6,12,18],yticks=[100,120,140,160,180])
        ax.text(.032,.95,'('+chr(99+3*j)+')',transform=ax.transAxes,va='top',fontsize=10.3)
        ax.set_ylabel('Gray level',labelpad=2)
        if j==0:
            ax.tick_params(labelbottom=False)
            ax.legend(loc='upper right',ncol=2,borderaxespad=.13,handlelength=1.95,columnspacing=1.05,fontsize=8.6,handletextpad=.45)
        else:
            ax.set_xlabel('Position along the line of centers (pixel)',labelpad=1)
    write('profiles','seed,position_px,single_gray,double_gray',profiles)
    export(fig,1)

def second(ex):
    data=[fields(ex[j][1][1-j],ex[j][0][1-j]) for j in range(2)]
    write('fields','seed,x_px,y_px,r,d,Pr,Pd',[[ex[k][0][0]['seed'],*site,*a] for k,(sites,ab) in enumerate(data) for site,a in zip(sites,ab)])
    fig=plt.figure(figsize=(6.35,2.99))
    labels=['$r$','$d$','$Pr$','$Pd$']
    xx,yy=np.meshgrid(np.linspace(-23,23,281),np.linspace(-23,23,281))
    for j,(sites,ab) in enumerate(data):
        for i,a in enumerate(ab.T):
            left=.015+.214*i+(.036 if i>=2 else 0)
            ax=fig.add_axes([left,.471-j*.456,1.32/6.35,1.32/2.99])
            scale=np.max(abs(ab[:,i%2]))
            assert np.max(abs(a))<=scale
            z=griddata(sites,a/scale,(xx,yy),method='linear')
            image=ax.imshow(z,interpolation='nearest',cmap=CM,vmin=-1,vmax=1)
            ax.text(-.016,1.01,'('+chr(97+j*4+i)+')',ha='left',va='top',transform=ax.transAxes,fontsize=10)
            if j==0:ax.set_title(labels[i],pad=3,fontsize=11)
            ax.set_axis_off()
    cb=fig.colorbar(image,cax=fig.add_axes([.923,.119,.018,.7]),ticks=[-1,-.5,0,.5,1])
    cb.ax.tick_params(labelsize=8.8,pad=2,size=2.5,direction='out')
    cb.outline.set_linewidth(.45)
    export(fig,2)

def counts(seq,method,cut):
    out=[0,0,0]
    for r in seq:
        q=choose(r['pred'],method,{method:cut})
        if len(q)!=2:continue
        if len(r['xy'])==1:out[0]+=1
        if len(r['xy'])==2:out[1 if match(r['xy'],q)==2 else 2]+=1
    return tuple(out)

def sweep(seq,method):
    """Score > threshold. Count each tie group at once."""
    events={}
    assert counts(seq,method,np.inf)[:2]==(0,0)
    for r in seq:
        p=r['pred']
        if len(r['xy']) not in (1,2) or not(p['single'] and p['double']):continue
        if p['single'][0]<=.06 and p['double'][0]<=.12:continue
        q=score(p,method)
        du=events.setdefault(q,np.zeros(2,dtype=int))
        if len(r['xy'])==1:du[0]+=1
        elif match(r['xy'],p['double'][1])==2:du[1]+=1
    vals=np.zeros(2,dtype=int)
    samples=[]
    for q,inc in sorted(events.items(),reverse=True):
        samples.append((q,*vals))
        vals+=inc
    samples.append((np.nextafter(q,-np.inf),*vals))
    for q,i,j in samples[::151]:assert counts(seq,method,q)[:2]==(i,j)
    return samples

def pairaxes():
    fig,axs=plt.subplots(1,2,figsize=(6.35,2.55))
    fig.subplots_adjust(left=.093,right=.98,wspace=.185,top=.815,bottom=.196)
    for j,ax in enumerate(axs):
        ax.text(.042,.95,['(a)  Mixed','(b)  Phase only'][j],transform=ax.transAxes,va='top',fontsize=9.6)
    return fig,axs

def third(studies):
    data=[]
    fig,axs=pairaxes()
    for ax,(group,rr) in zip(axs,studies.items()):
        vals=[]
        for gap in (6,8,10,12):
            sub=[r for r in rr if r['gap']==gap and len(r['xy'])==2]
            assert len(sub)==288
            def ok(r):
                if not r['pred']['double']:return False
                q=r['pred']['double'][1]
                return min(max(np.linalg.norm(np.subtract(u,v)) for u,v in zip(r['xy'],pp)) for pp in permutations(q))<=1.
            upper=sum(ok(r) for r in sub)
            g,s=[counts(sub,m,CUT[m])[1] for m in ('gain','projected')]
            assert upper>=max(g,s)
            data.append([group,gap,len(sub),upper,g,s])
            vals.append([upper,g,s])
        x=np.arange(6,13,2)
        top,g,s=np.array(vals).T*100/288
        ax.bar(x,top,width=.94,fc='#dddddd',ec='#aaa',linewidth=.45,label='Both candidates within 1 pixel',zorder=1)
        ax.plot(x,g,ls=(0,(4,2)),lw=1.,c=K,marker='o',mfc='white',ms=6.,mew=.86,label='Fit gain',zorder=2)
        ax.plot(x,s,ls='-',lw=1.05,c=R,marker='o',ms=2.85,mew=.55,label='Projection',zorder=3)
        ax.set(xlim=(4.95,13.05),ylim=(0,100),yticks=[0,20,40,60,80,100],xticks=x,xlabel='Center separation (pixel)')
    axs[0].set_ylabel('Fraction of two-defect images (%)')
    h,l=axs[0].get_legend_handles_labels()
    order=[2,0,1]
    fig.legend([h[i] for i in order],[l[i] for i in order],loc='upper center',ncol=3,bbox_to_anchor=(.53,1.005),handlelength=2.,columnspacing=1.6,handletextpad=.6)
    write('separation','modulation,separation_px,n,within_1_px,accepted_gain,accepted_projection',data)
    export(fig,3)

def fourth(studies):
    rec=list(csv.DictReader((ROOT.parent/'hog/results/phase_summary.csv').open()))
    data=[]
    checks=[]
    fig,axs=pairaxes()
    for j,(ax,(group,rr)) in enumerate(zip(axs,studies.items())):
        xmax=[3,30][j]
        for m,name,c,line in [('gain','Fit gain',K,(0,(4,2))),('projected','Projection',R,'-')]:
            trace=sweep(rr,m)
            data.extend([[group,m,*v] for v in trace])
            xs,ys=np.array([a[1:] for a in trace]).T
            ax.plot(100*xs/576,100*ys/1152,lw=1.15,c=c,ls=line,label=name,zorder=2)
            for cal,mark in [('B','o'),('Pcal','s')]:
                if cal=='Pcal' and group=='C':continue
                stats={r['outcome']:r for r in rec if r['calibration']==cal and r['test']==group}
                pref='gain' if m=='gain' else 'proj'
                cut=float(stats['both1'][pref+'_cut'])
                if cal=='B':assert np.isclose(cut,CUT[m])
                a,b,d=counts(rr,m,cut)
                assert tuple(int(stats[k][pref+'_n']) for k in ['split','both1','over1'])==(a,b,d)
                checks.append([group,cal,m,cut,a,b,d])
                ax.plot(100*a/576,100*b/1152,marker=mark,mec=c,mew=.72,mfc=c if cal=='B' else 'white',ms=2.35 if j and m=='projected' else 4.35,zorder=3)
        ax.set(xlim=(-.028*xmax,xmax),ylim=(0,100),xticks=np.linspace(0,xmax,7),
               yticks=[0,20,40,60,80,100],xlabel='False splits among single defects (%)')
        if not j:ax.set_xticklabels(['0','0.5','1','1.5','2','2.5','3'])
    axs[0].set_ylabel('Both centers within 1 pixel (%)')
    h,l=axs[0].get_legend_handles_labels()
    h.extend([Line2D([0],[0],c=K,ls='none',marker='o',ms=4.5),Line2D([0],[0],c=K,ls='none',marker='s',mfc='white',ms=4.5)])
    fig.legend(h,l+['Original','Recalibrated'],loc='upper center',bbox_to_anchor=(.53,1.005),ncol=4,columnspacing=1.25,handletextpad=.5,handlelength=2.)
    write('thresholds','modulation,method,strict_cut,splits_of_576,both_of_1152',data)
    write('operating_points','modulation,calibration,method,strict_cut,splits_of_576,both_of_1152,beyond_1_px_of_1152',checks)
    export(fig,4)

if __name__=='__main__':
    OUT=Path(sys.argv[1])
    OUT.mkdir(parents=True,exist_ok=True)
    check_code()
    tr.initialize()
    ex=get_examples()
    first(ex)
    second(ex)
    studies={'C':rows(ROOT.parent/'results/confirm.jsonl.gz'),'P':rows(ROOT/'P.jsonl.gz')}
    third(studies)
    fourth(studies)
