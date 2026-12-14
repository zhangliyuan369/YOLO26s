"""Offline localization of ring-like signatures, with optional background reference."""
import cv2
import numpy as np

from joint_fit import fit, normalize, remainder
from mixed_fit import evidence
from wide_fit import elliptic_field, local, refine_shape, shape_scores, suppress

CUT = .004
RATES = (.016,.020,.024,.028,.032)
Y,X = np.mgrid[-17:18,-17:18]
R2 = X*X+Y*Y
WEIGHT = np.exp(-.0045*R2)
WEIGHT /= WEIGHT.sum()


def validate(image):
    if image.shape!=(256,256) or image.dtype!=np.uint8:
        raise ValueError('Expected a native 256 x 256 grayscale uint8 crop')


def flatten(image,reference):
    validate(image)
    if reference is None:
        return image
    validate(reference)
    return image.astype(np.float32)*140/np.maximum(reference.astype(np.float32),40)


def response(signal,rates):
    # Only use observed pixels. No reflected rings are introduced at the crop edge.
    weight = cv2.filter2D(np.ones_like(signal),-1,WEIGHT,borderType=cv2.BORDER_CONSTANT)
    best = np.zeros_like(signal)
    for k in rates:
        phase = np.exp(1j*k*R2)
        kernel = WEIGHT*(phase-(WEIGHT*phase).sum())
        re = cv2.filter2D(signal,-1,kernel.real,borderType=cv2.BORDER_CONSTANT)
        im = cv2.filter2D(signal,-1,kernel.imag,borderType=cv2.BORDER_CONSTANT)
        np.maximum(best,cv2.magnitude(re,im),out=best)
    best /= np.maximum(weight,.55)
    best[:2] = best[-2:] = 0
    best[:,:2] = best[:,-2:] = 0
    return best


def peaks(score,old,limit,spacing):
    score = score.copy()
    for x,y in old:
        cv2.circle(score,(int(x),int(y)),spacing,0,-1)
    found = []
    for _ in range(limit):
        _,value,_,(x,y) = cv2.minMaxLoc(score)
        if value<.012:
            break
        found.append([x+.5,y+.5])
        cv2.circle(score,(x,y),spacing,0,-1)
    return found


def error(signal,q,k):
    mask = np.zeros(signal.shape,np.uint8)
    for x,y in q[:,:2]:
        cv2.circle(mask,(int(x),int(y)),16,1,-1)
    y,x = np.where(mask)
    odd = (x+y)%2==1
    xy = np.column_stack((x[odd],y[odd]))+.5
    pred = abs(elliptic_field(q,k,xy)[0])**2-1
    return float(np.mean((signal[y[odd],x[odd]]-pred)**2))


def accepted(params,scores):
    items = [[x,y,s] for (x,y),s in zip(params[:,:2],scores,strict=True)
             if s>=CUT and 0<=x<256 and 0<=y<256]
    return [[x,y] for x,y,_ in suppress(items,4.)]


def analyze(image,reference=None):
    """No true count, position, distance, background type or edge flag as inputs."""
    gray = flatten(image,reference)
    signal = normalize(gray)
    initial = peaks(response(signal,RATES),[],1,4)
    if not initial:
        return dict(circle=[],ellipse=[],adaptive=[],choice='empty')
    p,k = fit(signal,initial)
    extra = peaks(response(remainder(signal,p,k),[k]),p[:,:2],4,4)
    if extra:
        p,k = fit(signal,np.vstack([p[:,:2],extra]),k,steps=12)
    pattern = 1+signal-remainder(signal,p,k)
    bg = cv2.GaussianBlur(gray/np.maximum(pattern,.25),(0,0),3)
    corrected = gray/np.maximum(20.,bg)-1
    p,k = fit(corrected,p[:,:2],k,steps=10)
    q = refine_shape(corrected,p,k)
    isotropic = np.column_stack((p,np.zeros((len(p),2))))
    circle = accepted(p,evidence(signal,p,k))
    ellipse = accepted(q,shape_scores(signal,q,k))
    # Shared crop-level choice. The odd pixels also influence peak and background estimation.
    use = error(corrected,q,k)<.90*error(corrected,isotropic,k)
    return dict(circle=circle,ellipse=ellipse,adaptive=ellipse if use else circle,
                choice='ellipse' if use else 'circle')


def previous(image):
    validate(image)
    return [[x,y] for x,y,s in local(image,True) if s>=CUT]
