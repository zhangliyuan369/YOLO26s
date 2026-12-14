"""Multi-cluster proposals and elliptic-envelope refinement at native sampling."""
import cv2
import numpy as np
from scipy.optimize import least_squares

from joint_fit import envelope, fit, normalize, remainder, search
from mixed_fit import contrast, evidence, rescue_seed

SIDE = 144
RADIUS = 48


def elliptic_field(q, k, xy, *, jac=False):
    """q columns are x, y, Re, Im, log-width and the two quadrupole coefficients."""
    x = xy[:,0,None]-q[:,0]
    y = xy[:,1,None]-q[:,1]
    r2 = x*x+y*y
    a,b = x*x-y*y,2*x*y
    u,v = q[:,5],q[:,6]
    w = np.exp(np.clip(q[:,4],-5,-1))
    t = w*(r2+u*a+v*b)
    env,slope = envelope(t)
    wave = np.exp(1j*k*r2)
    basis = wave*env
    amp = q[:,2]+1j*q[:,3]
    parts = amp*basis
    total = 1+parts.sum(1)
    if not jac:
        return total,parts
    scale = 2*total.conj()[:,None]
    proj = (scale*wave*amp*slope).real
    phase = (1j*k*scale*parts).real
    j = np.empty((len(x),7*len(q)))
    j[:,0::7] = -2*(proj*w*(x*(1+u)+v*y)+phase*x)
    j[:,1::7] = -2*(proj*w*(y*(1-u)+v*x)+phase*y)
    j[:,2::7] = (scale*basis).real
    j[:,3::7] = -(scale*basis).imag
    j[:,4::7] = proj*t
    j[:,5::7] = proj*w*a
    j[:,6::7] = proj*w*b
    return abs(total)**2-1,j


def refine_shape(signal,p,k):
    mask = np.zeros(signal.shape,np.uint8)
    for x,y in p[:,:2]:
        cv2.circle(mask,(int(x),int(y)),17,1,-1)
    y,x = np.where(mask)
    use = (x+y)%2==0
    xy = np.column_stack([x[use],y[use]])+.5
    obs = signal[y[use],x[use]]
    start = np.column_stack((p,np.zeros((len(p),2)))).ravel()
    penalty = np.tile([.05,.05,.1,.1,.10,.16,.16],len(p))
    reg = np.diag(penalty)
    def residual(t):
        field,_ = elliptic_field(t.reshape(-1,7),k,xy)
        return np.r_[abs(field)**2-1-obs,penalty*(t-start)]
    def jac(t):
        return np.vstack([elliptic_field(t.reshape(-1,7),k,xy,jac=True)[1],reg])
    result = least_squares(residual,start,jac=jac,method='lm',max_nfev=7,ftol=1e-5)
    q = result.x.reshape(-1,7)
    # u,v encode (aspect^2 - 1)/(aspect^2 + 1) times cos/sin(2 theta).
    if (not np.isfinite(q).all() or np.max(np.linalg.norm(q[:,5:],axis=1))>.65
            or np.max(np.linalg.norm(q[:,:2]-p[:,:2],axis=1))>2):
        return start.reshape(-1,7)
    return q


def shape_scores(signal,q,k):
    out = []
    offsets = np.array([[0,0],[2,0],[-2,0],[0,2],[0,-2]])
    for i,(x,y) in enumerate(q[:,:2]):
        v,u = np.mgrid[-17:18,-17:18]
        u,v = u+int(x),v+int(y)
        r2 = (u+.5-x)**2+(v+.5-y)**2
        take = ((u+v)%2==1)&(r2>=25)&(r2<=256)&(u>=2)&(v>=2)&(u<signal.shape[1]-2)&(v<signal.shape[0]-2)
        if take.sum()<80:
            out.append(0.)
            continue
        xy = np.column_stack((u[take],v[take]))[None]+offsets[:,None,:]
        obs = contrast(signal[xy[:,:,1],xy[:,:,0]])
        field,parts = elliptic_field(q,k,xy.reshape(-1,2)+.5)
        full = contrast((abs(field)**2).reshape(5,-1))
        reduced = contrast((abs(field-parts[:,i])**2).reshape(5,-1))
        gain = np.mean((obs-reduced)**2-(obs-full)**2)
        out.append(float(np.sqrt(max(0.,gain))))
    return out


def local(gray,elliptic):
    signal = normalize(gray)
    initial = rescue_seed(signal)
    if not initial:
        return []
    p,k = fit(signal,initial)
    area = np.zeros(signal.shape,np.uint8)
    area[18:-18,18:-18] = 1
    extra = search(remainder(signal,p,k),k,area,p[:,:2])
    if extra:
        p,k = fit(signal,np.vstack([p[:,:2],extra]),k,steps=9)
    pattern = 1+signal-remainder(signal,p,k)
    bg = cv2.GaussianBlur(gray/np.maximum(pattern,.25),(0,0),3)
    corrected = gray/np.maximum(20.,bg)-1
    q,k = fit(corrected,p[:,:2],k,steps=8)
    if elliptic:
        q = refine_shape(corrected,q,k)
        scores = shape_scores(signal,q,k)
    else:
        scores = evidence(signal,q,k)
    return np.column_stack([q[:,:2],scores]).tolist()


def suppress(points,distance):
    keep = []
    for x,y,s in sorted(points,key=lambda row:-row[2]):
        if all((x-u)**2+(y-v)**2>=distance**2 for u,v,_ in keep):
            keep.append((x,y,s))
    return keep


def optical(gray):
    signal = normalize(gray)
    y,x = np.mgrid[-17:18,-17:18]
    r2 = x*x+y*y
    w = np.exp(-.0045*r2)
    w /= w.sum()
    strength = np.zeros_like(signal)
    for k in (.016,.020,.024,.028,.032):
        phase = np.exp(1j*k*r2)
        kernel = w*(phase-(phase*w).sum())
        score = cv2.magnitude(cv2.filter2D(signal,-1,kernel.real),cv2.filter2D(signal,-1,kernel.imag))
        np.maximum(strength,score,out=strength)
    v,u = np.where((strength>=.012)&(strength==cv2.dilate(strength,np.ones((13,13),np.uint8))))
    valid = (u>=18)&(v>=18)&(u<gray.shape[1]-18)&(v<gray.shape[0]-18)
    return suppress(np.column_stack([u[valid]+.5,v[valid]+.5,strength[v[valid],u[valid]]]).tolist(),RADIUS)


def regions(boxes):
    return suppress([((l+r)/2,(t+b)/2,s) for l,t,r,b,s in boxes if s>=.25],RADIUS)


def resolve(gray,anchors,elliptic=True):
    points = []
    for x,y,_ in anchors:
        l = max(0,min(int(x)-SIDE//2,gray.shape[1]-SIDE))
        t = max(0,min(int(y)-SIDE//2,gray.shape[0]-SIDE))
        crop = gray[t:t+SIDE,l:l+SIDE]
        points.extend((u+l,v+t,s) for u,v,s in local(crop,elliptic))
    return suppress(points,5)
