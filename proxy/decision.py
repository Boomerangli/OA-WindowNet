"""Decision ablations for ReCoOP. All inference functions are clip independent and label blind."""
import numpy as np
from calibrate import angle,aggregate,temporal,decode
from learn_confidence import _at

NAMES=('Level','Window','Hit','Selected')
BASIC=(.0, .0)
ABLATIONS={'Level':(1,0,0.,.5),'Window':(0,1,0.,.5),'Hit':(0,0,.4,.35)}
GRID=[(g,w,l,c) for g in (0,1) for w in (0,1)
      for l,c in [(0.,.5),(.4,.25),(.4,.35),(.4,.50),(.7,.25),(.7,.35),(.7,.50)]]

def raw(v):
    """Original probabilities and a symmetric input-level ensemble using branch confidence weights."""
    if v.shape[1:]!=(3,2,50,13,5):raise ValueError('views')
    orig=aggregate(v[:,0])
    a=temporal(orig)
    p0=(orig[...,0]+orig[...,1])*.5
    b,c=aggregate(v[:,1]),aggregate(v[:,2])
    fuse=.5*orig+.25*(b+c)
    for field,p in ((2,0),(3,0),(4,1)):
        den=fuse[...,p]
        num=.5*orig[...,p]*orig[...,field]+.25*(b[...,p]*b[...,field]+c[...,p]*c[...,field])
        fuse[...,field]=np.divide(num,den,out=orig[...,field].copy(),where=den>1e-8)
    p1=(fuse[...,0]+fuse[...,1])*.5
    az=angle(a)
    gain_delta=np.clip(angle(temporal(fuse))-az,-15.,15.)
    return np.stack((p0,p1,az,gain_delta,a[...,4]),axis=-1).astype(np.float32)

def all_raw(v):
    out=np.empty((len(v),50,13,5),np.float32)
    for j in range(0,len(v),64):
        out[j:j+64]=raw(v[j:j+64])
    return out

def guide(az,sector):
    """Continuous maximum of an angular prior plus the probability of a 20 degree hit.
    The network scores overlapping windows, not disjoint probability masses.
    """
    if sector.shape!=az.shape+(37,):raise ValueError('angle posterior input')
    out=az.copy()
    grid=np.arange(-90.,91.,5.,dtype=np.float32)
    for start in range(0,len(az),32):
        sl=slice(start,start+32)
        base=az[sl].reshape(-1)
        s=sector[sl].reshape(-1,len(grid)).astype(np.float32)
        mx=s.max(1)
        chosen=mx>.05
        if not chosen.any():continue
        u=base[chosen]
        t=s[chosen]
        score=.55*np.exp(-.5*((grid[None]-u[:,None])/23.)**2)+.45*t/(.2+mx[chosen,None])
        mid=score.argmax(axis=1)
        ix=np.arange(len(mid))
        lo=score[ix,(mid-1).clip(min=0)];hi=score[ix,(mid+1).clip(max=36)]
        curvature=2*score[ix,mid]-lo-hi
        offset=np.divide(.5*(hi-lo),curvature,out=np.zeros_like(lo),where=curvature>1e-6)
        offset[(mid==0)|(mid==36)]=0.
        peak=grid[mid]+5*offset.clip(-.5,.5)
        strength=(mx[chosen]/(.2+mx[chosen]))
        refined=base.copy()
        refined[chosen]=np.clip(u+strength*np.clip(peak-u,-15.,15.),-90.,90.)
        out[sl]=refined.reshape(az[sl].shape)
    return out

def estimate(components,reference_az,posterior,use_prior=None):
    """Compute all spatial hypotheses before any activity selection."""
    a=reference_az if use_prior is None else use_prior
    b=np.clip(a+components[...,3],-90.,90.)
    return {(0,0):a,(0,1):guide(a,posterior),(1,0):b,(1,1):guide(b,posterior)}

def activity(components,confidence,params):
    g,_,lam,threshold=params
    p=components[...,g]
    if lam==0:return p>.5
    if not np.isfinite(confidence).all():raise ValueError('nonfinite confidence')
    return (1-lam)*(p-.5)+lam*(confidence-threshold)>0.
