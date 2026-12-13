"""Phase-independent fringe evidence on samples omitted by the nonlinear fit."""
import cv2
import numpy as np

from joint_fit import components, fit, frequency, normalize, remainder, search
from weak_predict import locate

FIXED = ('v2','imag_raw','v3','amp_raw','amp_bg')
TUNED = ('magnitude','evidence','rescue')
MODES = FIXED+TUNED


def rescue_seed(signal):
    """One initialization from a bank over the full image, with no source-count input."""
    y,x = np.mgrid[-17:18,-17:18]
    r2 = x*x+y*y
    w = np.exp(-.0045*r2)
    w /= w.sum()
    best, point = .012, []
    for rate in (.016,.020,.024,.028,.032):
        wave = np.exp(1j*rate*r2)
        kernel = w*(wave-(wave*w).sum())
        response = np.hypot(cv2.filter2D(signal,-1,kernel.real),
                            cv2.filter2D(signal,-1,kernel.imag))
        value, (ix,iy) = cv2.minMaxLoc(response[18:-18,18:-18])[1::2]
        if value>best:
            best, point = value, [[ix+18.5,iy+18.5]]
    return point


def contrast(a):
    # Second difference with stride two keeps each checkerboard parity separate.
    return a[0]-.25*(a[1]+a[2]+a[3]+a[4])


def evidence(signal, params, rate):
    """Loss reduction on odd-parity annuli when each fitted source is added back.

    Coordinates and amplitudes are optimized on even parity by joint_fit.fit.
    Candidates and background estimation still use the whole frame.
    """
    out = []
    offsets = np.array([[0,0],[2,0],[-2,0],[0,2],[0,-2]])
    h,w = signal.shape
    for i,p in enumerate(params):
        x,y = p[:2]
        v,u = np.mgrid[-17:18,-17:18]
        u,v = u+int(x),v+int(y)
        r2 = (u+.5-x)**2+(v+.5-y)**2
        take = ((u+v)%2==1)&(r2>=25)&(r2<=256)&(u>=2)&(v>=2)&(u<w-2)&(v<h-2)
        if take.sum()<80:
            out.append(0.)
            continue
        xy = np.column_stack((u[take],v[take]))[None]+offsets[:,None,:]
        obs = contrast(signal[xy[:,:,1],xy[:,:,0]])
        field,_,_,_,_,basis,_,amp = components(np.r_[params.ravel(),rate],xy.reshape(-1,2)+.5)
        full = contrast((abs(field)**2).reshape(5,-1))
        reduced = contrast((abs(field-basis[:,i]*amp[i])**2).reshape(5,-1))
        gain = np.mean((obs-reduced)**2-(obs-full)**2)
        out.append(float(np.sqrt(max(0.,gain))))
    return out


def candidates(gray, boxes):
    initial = [p[:2] for p in locate(gray,boxes)]
    result = {m:[] for m in MODES}
    signal = normalize(gray)
    centers = initial or rescue_seed(signal)
    if not centers:
        return result
    area = np.zeros(gray.shape,np.uint8)
    if initial:
        for l,t,r,b,score in boxes:
            if score>=.25:
                area[int(t):int(np.ceil(b)),int(l):int(np.ceil(r))] = 1
    else:
        area[18:-18,18:-18] = 1
    p,k = fit(signal,centers,frequency(signal,centers))
    extra = search(remainder(signal,p,k),k,area,p[:,:2])
    if extra:
        p,k = fit(signal,np.vstack([p[:,:2],extra]),k,steps=9)
    pattern = 1+signal-remainder(signal,p,k)
    bg = cv2.GaussianBlur(gray/np.maximum(pattern,.25),(0,0),3)
    q,rate = fit(gray/np.maximum(20.,bg)-1,p[:,:2],k,steps=8)
    scores = evidence(signal,q,rate)
    scored = np.column_stack((q[:,:2],scores)).tolist()
    result['rescue'] = scored
    if initial:
        result['v2'] = initial
        result['imag_raw'] = p[p[:,3]>=.018,:2].tolist()
        result['v3'] = q[q[:,3]>=.018,:2].tolist()
        result['amp_raw'] = p[np.hypot(p[:,2],p[:,3])>=.03,:2].tolist()
        mag = np.hypot(q[:,2],q[:,3])
        result['amp_bg'] = q[mag>=.03,:2].tolist()
        result['magnitude'] = np.column_stack((q[:,:2],mag)).tolist()
        result['evidence'] = scored
    return result


def gate(predictions, method, thresholds):
    if method in FIXED:
        return predictions[method]
    key = 'rescue' if method=='evidence' else method
    return [p[:2] for p in predictions[method] if p[2]>=thresholds[key]]
