"""Shared chirp fit for coherent sources. No template uses scene labels or true z."""
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.special import j1

# A softened circular-aperture envelope. Table index is squared Bessel argument.
_Q = np.arange(0., 512., .01)
_ENV = np.ones_like(_Q)
_ENV[1:] = 2*j1(np.sqrt(_Q[1:]))/np.sqrt(_Q[1:])
_ENV *= np.exp(-.009*_Q)
_DER = np.gradient(_ENV, .01)
_U, _V = np.meshgrid(np.arange(-17,18),np.arange(-17,18))
_R2 = _U**2+_V**2
_K = np.linspace(.015, .032, 18)
_BASIS = np.exp((-0.0045-1j*_K[:,None,None])*_R2)
_BASIS -= _BASIS.mean((1,2), keepdims=True)


def normalize(gray):
    x = gray.astype(np.float32)
    return x/np.maximum(cv2.GaussianBlur(x,(0,0),7),20.)-1.


def frequency(signal, centers):
    patches = []
    for x,y in centers:
        patches.append(cv2.getRectSubPix(signal,(35,35),(float(x-.5),float(y-.5))))
    energy = abs(_BASIS.reshape(len(_K),-1) @ np.reshape(patches,(len(patches),-1)).T)**2
    return float(_K[energy.sum(axis=1).argmax()])


def envelope(q):
    idx = np.clip(q*100,0,len(_Q)-2.)
    i = idx.astype(np.int32)
    return _ENV[i]+(idx-i)*(_ENV[i+1]-_ENV[i]), _DER[i]


def components(params, samples):
    p = params[:-1].reshape(-1,5)
    dx = samples[:,0,None] - p[:,0]
    dy = samples[:,1,None] - p[:,1]
    r2 = dx*dx+dy*dy
    w = np.exp(np.clip(p[:,4],-5,-1))
    env, slope = envelope(r2*w)
    phase = np.exp(1j*params[-1]*r2)
    basis = env*phase
    amp = p[:,2]+1j*p[:,3]
    wave = 1+basis@amp
    return wave, dx, dy, r2, w, basis, phase*slope, amp


def fit(signal, centers, k=None, steps=12, *, coherent=True):
    """Estimate all coordinates, complex amplitudes, envelope widths and one chirp rate."""
    centers = np.asarray(centers,float).reshape(-1,2)
    if k is None:
        k = frequency(signal, centers)
    mask = np.zeros(signal.shape,np.uint8)
    for x,y in centers:
        cv2.circle(mask,(int(x),int(y)),16,1,-1)
    y,x = np.where(mask)
    take = (x+y)%2==0
    coords = np.column_stack((x[take],y[take]))+.5
    obs = signal[y[take],x[take]]
    init = np.zeros((len(centers),5))
    init[:,:2] = centers
    init[:,4] = np.log((7.5*k)**2)
    params = np.r_[init.ravel(),k]
    b = components(params,coords)[5]
    ab = np.linalg.lstsq(np.column_stack([2*b.real,-2*b.imag]),obs,rcond=None)[0]
    init[:,2:4] = ab.reshape(2,-1).T
    params[:-1] = init.ravel()
    penalty = np.r_[np.tile([.025,.025,.1,.1,.085],len(centers)),20.]
    reg = np.diag(penalty)
    cached = [None,None]

    def field(p):
        if not np.array_equal(p,cached[0]):
            cached[:] = [p.copy(),components(p,coords)]
        return cached[1]

    def residual(p):
        wave,_,_,_,_,basis,_,amp = field(p)
        intensity = abs(wave)**2-1 if coherent else (abs(1+basis*amp)**2-1).sum(1)
        return np.r_[intensity-obs,penalty*(p-params)]

    def jac(p):
        wave,dx,dy,r2,w,basis,slope,amp = field(p)
        scale = 2*wave.conj()[:,None] if coherent else 2*(1+basis*amp).conj()
        dc = scale*basis
        dr = (scale*(slope*w+1j*p[-1]*basis)*amp).real
        j = np.empty((len(obs),len(p)))
        j[:,0:-1:5] = -2*dx*dr
        j[:,1:-1:5] = -2*dy*dr
        j[:,2:-1:5] = dc.real
        j[:,3:-1:5] = -dc.imag
        j[:,4:-1:5] = (scale*slope*amp).real*w*r2
        j[:,-1] = -(dc*amp*r2).imag.sum(1)
        return np.vstack([j,reg])

    result = least_squares(residual,params,jac=jac,method='lm',max_nfev=steps,ftol=1e-5)
    p = result.x[:-1].reshape(-1,5)
    if (not np.isfinite(result.x).all() or not .012 < result.x[-1] < .036
            or np.max(np.linalg.norm(p[:,:2]-centers,axis=1))>5):
        return init, k
    return p, float(result.x[-1])


def remainder(signal, params, k):
    field = np.ones(signal.shape,complex)
    for p in params:
        x,y = p[:2].astype(int)
        roi = np.s_[max(y-37,0):y+38,max(x-37,0):x+38]
        iy,ix = np.indices(field[roi].shape)
        xy = np.column_stack((ix.ravel()+max(x-37,0),iy.ravel()+max(y-37,0)))+.5
        field[roi] += (components(np.r_[p,k],xy)[0]-1).reshape(ix.shape)
    return (signal-(abs(field)**2-1)).astype(np.float32)


def search(signal, k, area, centers):
    """Locate additional peaks in the residual inside the original detector regions."""
    kern = np.exp(-.0045*_R2)
    wave = np.exp(1j*k*_R2)
    kernel = kern*(wave-(wave*kern).sum()/kern.sum())/kern.sum()
    response = np.hypot(cv2.filter2D(signal,-1,kernel.real),cv2.filter2D(signal,-1,kernel.imag))
    valid = area.copy()
    for x,y in centers:
        cv2.circle(valid,(int(x),int(y)),9,0,-1)
    response[valid==0] = 0
    found = []
    for _ in range(4):
        y,x = np.unravel_index(response.argmax(),response.shape)
        if response[y,x]<.012:
            break
        found.append([x+.5,y+.5])
        cv2.circle(response,(int(x),int(y)),9,0,-1)
    return found


def proposals(gray, boxes, initial):
    """Return ablations and scored proposals, without using the scene geometry."""
    centers = np.asarray(initial,float).reshape(-1,2)
    if not len(centers):
        return {name: [] for name in METHODS}
    signal = normalize(gray)
    rate = frequency(signal, centers)
    additive,_ = fit(signal,centers,rate,coherent=False)
    p,k = fit(signal,centers,rate)
    fixed = p[:,:2].copy().tolist()
    area = np.zeros(gray.shape,np.uint8)
    for l,t,r,b,_ in boxes:
        area[max(0,int(t)):int(np.ceil(b)),max(0,int(l)):int(np.ceil(r))] = 1
    add = search(remainder(signal,p,k),k,area,p[:,:2])
    if add:
        p,k = fit(signal, np.vstack([p[:,:2],add]),k,steps=9)
    def scored(q):
        # Positive quadrature follows the absorptive soft-screen convention
        # of this simulator. It is not a generic camera calibration.
        return np.column_stack((q[:,:2],q[:,3])).tolist()
    # Correct the low-frequency background estimate after dividing out fitted fringes.
    pattern = 1+signal-remainder(signal,p,k)
    background = cv2.GaussianBlur(gray/np.maximum(pattern,.25),(0,0),3)
    updated = gray/np.maximum(20.,background)-1
    q,_ = fit(updated,p[:,:2],k,steps=8)
    return dict(v2=centers.tolist(),additive=additive[:,:2].tolist(),coherent=fixed,
                amplitude=p[np.hypot(p[:,2],p[:,3])>=.03,:2].tolist(),
                residual=scored(p),corrected=scored(q))


FIXED = ('v2','additive','coherent','amplitude')
TUNED = ('residual','corrected')
METHODS = FIXED + TUNED
