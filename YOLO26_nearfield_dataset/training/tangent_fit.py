"""V9: challenge a proposed second center with the tangent space of one ring."""
import numpy as np

from fringe_fit import maximum, maps
from joint_fit import fit, remainder
from nearfield_fit import RATES, response
from wide_fit import elliptic_field, refine_shape

OFF = np.array([[0,0],[2,0],[-2,0],[0,2],[0,-2]])
FILTER = np.array([1.,-.25,-.25,-.25,-.25])


def propose(f):
    """Replay the frozen v7 candidates, retaining parameters for image-domain checks."""
    first = maximum(response(f, RATES))
    if first is None:
        return [], None
    p,k = fit(f,[first])
    r = response(remainder(f,p,k),[k])
    y,x = np.ogrid[:256,:256]
    dist = (x+.5-p[0,0])**2+(y+.5-p[0,1])**2
    r[(dist<16)|(dist>361)] = 0
    second = maximum(r)
    opts = [(p,k)]
    if second is not None:
        opts.append(fit(f,[p[0,:2],second],k,steps=18))
    v,u = np.where((dist<=529)&((x+y)%2==1))
    xy = np.column_stack((u,v))+.5
    obs = f[v,u]
    rows = []
    for params, rate in opts:
        circle = np.column_stack([params,np.zeros((len(params),2))])
        for label,q in [('circle',circle),('ellipse',refine_shape(f,params,rate))]:
            centers = q[:,:2]
            if (centers<0).any() or (centers>=256).any():
                continue
            if len(q)==2 and np.linalg.norm(centers[1]-centers[0])<4:
                continue
            model = abs(elliptic_field(q,rate,xy)[0])**2-1
            gain = float(model@(2*obs-model))
            rows.append((float(gain-.10*len(q)*(label=='ellipse')), q, rate))
    return rows,(u,v)


def tangent(q,k,xy):
    """Seven first derivatives of single-source intensity and a common chirp derivative."""
    intensity,j = elliptic_field(q,k,xy,jac=True)
    field,_ = elliptic_field(q,k,xy)
    r2 = ((xy-q[0,:2])**2).sum(1)
    dk = -2*np.imag(field-1)*r2
    return intensity,np.column_stack([j,dk])


def residualize(a, j):
    # Normalize the columns before applying the pseudoinverse to both signals.
    basis = j / np.maximum(1e-12, np.linalg.norm(j,axis=0))
    return a - basis @ np.linalg.lstsq(basis,a,rcond=1e-6)[0]


def cosine(a):
    scale = np.linalg.norm(a,axis=0)
    if scale.min()<1e-9:
        return -1.
    return float(np.clip(a[:,0]@a[:,1]/np.prod(scale),-1,1))


def verify(image, restored, sites, single, double):
    _, q, k = single
    _, p, h = double
    u,v = sites
    keep = (u>=2)&(u<254)&(v>=2)&(v<254)
    pixels = (np.column_stack([u[keep],v[keep]])[None]+OFF[:,None,:]).reshape(-1,2)
    x,y = pixels.T
    xy = pixels+.5
    one,j = tangent(q,k,xy)
    two = abs(elliptic_field(p,h,xy)[0])**2-1
    # Log intensity converts positive multiplicative background to an additive term.
    def log_signal(z):
        return np.log(np.maximum(1+z,.15))
    jo = j / np.maximum(1+one,.15)[:,None]
    signals = np.column_stack([np.log(np.maximum(image[y,x].astype(float),1))-log_signal(one),
                               log_signal(two)-log_signal(one),
                               log_signal(restored[y,x])-log_signal(one)])
    def highpass(a):
        return np.einsum('i,ijk->jk',FILTER,a.reshape(5,-1,a.shape[1]))
    data,basis = highpass(signals),highpass(jo)
    proj = residualize(data,basis)
    local = signals[:keep.sum(),:2]
    plane = np.column_stack([np.ones(len(local)),xy[:len(local)]-q[0,:2]])
    # BIC-style residual contrast on the restored map. Conditional candidates,
    # spatial dependence and regularization preclude a literal Bayes factor.
    pts = np.column_stack([u,v])+.5
    obs = restored[v,u]
    def loss(params, rate):
        err = obs - (abs(elliptic_field(params,rate,pts)[0])**2-1)
        return max(1e-15, float(err@err))
    extra = len(p)*(5+2*int(np.any(p[:,5:]))) - (5+2*int(np.any(q[:,5:])))
    bic = len(pts)*np.log(loss(q,k)/loss(p,h)) - extra*np.log(len(pts))
    return dict(bic=float(bic),raw=cosine(data[:,:2]), projected=cosine(proj[:,:2]),
                no_filter=cosine(residualize(local,np.column_stack([jo[:len(local)],plane]))),
                no_shape=cosine(residualize(data[:,:2],basis[:,[0,1,2,3,4,7]])),
                restored=cosine(proj[:,[2,1]]),
                support=int(keep.sum()),
                retained=float(np.linalg.norm(proj[:,1])/max(1e-10,np.linalg.norm(data[:,1]))))


def infer(net,image):
    f,_ = maps(net,image)
    rows,sites = propose(f)
    def best(n):
        return max((r for r in rows if len(r[1])==n),key=lambda v:v[0],default=None)
    s,d = best(1),best(2)
    def unpack(r):
        if r is None:
            return None
        return [r[0],r[1][:,:2].tolist()]
    answer = dict(single=unpack(s),double=unpack(d))
    if s is not None and d is not None:
        answer.update(verify(image,f,sites,s,d))
    return answer
