"""Train-only ReCoOP decision and localization calibration.

Calibrate on fold3, including the two original inner-validation rooms. They are
not independent of the published network's training set. Fold4 is only scored
after all parameters are written and frozen. No test labels enter this module.
"""
from __future__ import annotations
import argparse, json, hashlib
from pathlib import Path
import numpy as np
from recmetrics import load_truth,score_arrays,_fold
from calibrate_distance import fit_distance,apply_distance

# Number of virtual clips used to shrink small-class estimates toward the original.
PRIOR=64
MODES=['Author','Swap','Temporal','Calibrated']

def angle(p):
    return _fold(np.degrees(np.arctan2(p[...,3],p[...,2]))).astype(np.float32)

def aggregate(views):
    # The mirrored y-coordinate has already been mapped to the original frame.
    # Use confidence weights to prevent low-confidence directions pulling toward zero.
    a,b=views[:,0],views[:,1]
    out=(a+b)*0.5
    for col,conf in ((2,0),(3,0),(4,1)):
        total=a[...,conf]+b[...,conf]+1e-8
        out[...,col]=(a[...,col]*a[...,conf]+b[...,col]*b[...,conf])/total
    return out

def temporal(p):
    # Temporal smoothing never crosses the 5 s boundary. Central estimate gets 4x weight.
    def filt(z):
        v=z*4
        v[:,1:]+=z[:,:-1]
        v[:,:-1]+=z[:,1:]
        return v
    out=p.copy()
    for col,conf in ((2,0),(3,0),(4,1)):
        w=np.square(p[...,conf])
        out[...,col]=filt(p[...,col]*w)/(filt(w)+1e-8)
    return out

def dense(truth):
    # Only one-reference cells have unambiguous calibration targets.
    size=len(truth.stop)*650
    count=np.bincount(truth.cells,minlength=size)
    keep=count[truth.cells]==1
    az,d=np.zeros(size,np.float32),np.zeros(size,np.float32)
    az[truth.cells[keep]]=truth.angles[keep]
    d[truth.cells[keep]]=truth.cm[keep]/100
    return (x.reshape(-1,50,13) for x in [az,d,count])

def angular_scale(pred,az,d):
    pred_az=angle(pred)
    good=(d>0)&(np.abs(pred_az)>5)&(pred[...,0]+pred[...,1]>1)
    ans=[]
    for k in range(13):
        chosen=good[:,:,k]
        x=pred_az[:,:,k][chosen].astype(float)
        y=az[:,:,k][chosen].astype(float)
        if not len(x):
            ans.append(1.)
            continue
        idx=np.argsort(y/x)
        cdf=np.cumsum(np.abs(x[idx]))
        q=(y/x)[idx[np.searchsorted(cdf,0.5*cdf[-1])]]
        w=chosen.sum(1).astype(float)
        n_eff=w.sum()**2/np.square(w).sum()
        ans.append(float(1+np.clip(q-1,-0.12,0.12)*n_eff/(n_eff+PRIOR)))
    return ans

def probability(p,cfg):
    lam=np.array(cfg['doa_weight'],np.float32)
    return p[...,0]*lam+p[...,1]*(1-lam)

def adjust(p,cfg):
    return np.clip(angle(p)*np.asarray(cfg['angle_scale'],np.float32),-90,90),apply_distance(p,cfg['distance'])[...,4]

def fit_events(pred,corrected,truth,ref):
    # Grid search uses only fold3. Every candidate preserves the same spatial prediction.
    # Optimize score from counts. Duplicate references use a single best spatial match.
    _,allstats=score_arrays(truth,np.ones(pred.shape[:3],bool),*corrected)
    target=np.zeros(len(truth.cluster)*650,np.int8)
    ids=truth.cells
    error=np.abs(_fold(np.rint(corrected[0].flat[ids].astype(float)))-truth.angles)
    starts=np.r_[0,np.flatnonzero(np.diff(ids))+1]
    minima=np.minimum.reduceat(error,starts)
    best=np.flatnonzero(error==np.repeat(minima,np.diff(np.r_[starts,len(ids)])))
    best=best[np.r_[True,np.diff(ids[best])!=0]]
    dist_error=np.abs(np.rint(100.0*corrected[1].flat[ids[best]].astype(float))-truth.cm[best])
    target[ids[best]]=(error[best]<=20)&(dist_error<=truth.cm[best])
    target=target.reshape(-1,50,13)
    np.testing.assert_array_equal(target.sum((0,1)),allstats[:,0].sum(0))
    weights=[];thresholds=[]
    for k in range(13):
        counts=ref[...,k].sum(1)
        n=int(counts.sum())
        neff=float(n*n/np.square(counts).sum()) if n else 0
        w=neff/(neff+PRIOR)
        a,b=pred[...,k,0].ravel(),pred[...,k,1].ravel()
        pos=target[...,k].ravel()
        best=(-np.inf,.5,.5)
        for r in (.5,.75,.25,1.,0.):
            q=a*r+b*(1-r)
            for th in (.5,.45,.55,.4,.6,.35,.65,.30,.25):
                act=q>th
                match=int(np.count_nonzero(act&pos))
                count=int(np.count_nonzero(act))
                f=2*match/max(1,n+count)
                # Penalize dramatic changes for marginal gains.
                objective=f-0.008*((r-.5)**2+4*(th-.5)**2)
                if objective>best[0]:best=(objective,r,th)
        weights.append(.5+w*(best[1]-.5))
        thresholds.append(.5+w*(best[2]-.5))
    return weights,thresholds

def fit(views,truth):
    pred=temporal(aggregate(views))
    az,d,counts=dense(truth)
    cfg=dict(angle_scale=angular_scale(pred,az,d),distance=fit_distance(pred,d),
             fold3_clips=len(views),protocol='ReCoOP-mirror-cal-v1')
    cfg['doa_weight'],cfg['threshold']=fit_events(pred,adjust(pred,cfg),truth,counts)
    return cfg

def decode(views,mode,cfg):
    if mode not in MODES:raise ValueError(mode)
    p=views[:,0] if mode=='Author' else aggregate(views)
    if mode in ('Temporal','Calibrated'):p=temporal(p)
    if mode=='Calibrated':
        return probability(p,cfg)>np.array(cfg['threshold'],np.float32),*adjust(p,cfg)
    return (p[...,0]+p[...,1])>1.0,angle(p),p[...,4]

def main():
    ap=argparse.ArgumentParser()
    for flag in ['folder','manifest','data-root']:ap.add_argument('--'+flag,type=Path,required=True)
    a=ap.parse_args()
    s=json.loads(a.manifest.read_text())['splits']
    clips=s['inner_val']+s['inner_train'][::8]
    if any(c['fold']!=3 for c in clips): raise ValueError('Only fold3 may enter calibration')
    if not np.load(a.folder/'cal_done.npy').all(): raise ValueError('incomplete calibration')
    views=np.load(a.folder/'cal_views.npy',mmap_mode='r')
    assert len(views)==len(clips)
    cfg=fit(views,load_truth(clips,a.data_root))
    cfg.update(calibration_sha256=hashlib.sha256((a.folder/'cal_views.npy').read_bytes()).hexdigest(),
               split_sha256=hashlib.sha256(a.manifest.read_bytes()).hexdigest())
    target=a.folder/'calibration.json'
    if target.exists():
        if json.loads(target.read_text())!=cfg:raise RuntimeError('Calibration has already been frozen')
    else:
        target.write_text(json.dumps(cfg,indent=2,allow_nan=False))
    print('Calibration fixed',len(clips),hashlib.sha256(target.read_bytes()).hexdigest())
if __name__=='__main__':main()
