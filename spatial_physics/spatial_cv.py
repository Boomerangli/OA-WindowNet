"""Independent angular cue estimation from stereo features, calibrated on fold3 alone."""
import numpy as np
from pathlib import Path
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from spatial_features import features,mirror
SEED=20251230

def collect(datadir,sets):
    store=[]
    for key in ('inner_val','inner_train'):
        entries=sets[key]
        raw=np.load(datadir/f'feats_{key}.npy',mmap_mode='r')
        y=np.load(datadir/f'labels_{key}.npy',mmap_mode='r')
        assert all(c['fold']==3 for c in entries) and len(raw)==len(entries)==len(y)
        groups=np.array([c['cluster_id'] for c in entries])
        for i in range(0,len(raw),32):
            a=slice(i,i+32)
            block=y[a]
            v=block[:,:,:,0,:]>.5
            solo=v.sum((2,3))==1
            n,t,tr,k=np.nonzero(v & solo[:,:,None,None])
            xx=block[n,t,tr,1,k]
            yy=block[n,t,tr,2,k]
            p=features(raw[a])[n,t]
            target=np.rad2deg(np.arctan2(yy,xx))
            assert np.max(np.abs(target),initial=0)<90.01
            store.append((p,target,groups[n+i]))
            if i%3072==0:print('features',key,i,len(entries),flush=True)
        del raw,y
    return tuple(np.concatenate(v) for v in zip(*store))

def learn(x,y,rooms,mixes,indices):
    rng=np.random.default_rng(SEED)
    # Balance the held-in rooms; use the same budget regardless of clip count.
    picked=[]
    for k in np.unique(rooms[indices]):
        j=indices[rooms[indices]==k]
        picked.append(rng.choice(j,size=min(12000,len(j)),replace=False))
    idx=np.concatenate(picked)
    weight=1/np.sqrt(np.bincount(mixes[idx])[mixes[idx]])
    weight/=np.bincount(rooms[idx],weights=weight)[rooms[idx]]
    weight/=weight.mean()
    xx=x[idx];yy=y[idx]
    net=HistGradientBoostingRegressor(loss='absolute_error',learning_rate=.1,max_iter=60,max_leaf_nodes=12,
             max_depth=5,max_bins=64,min_samples_leaf=80,early_stopping=False,random_state=SEED)
    net.fit(np.concatenate([xx,mirror(xx)]),np.r_[yy,-yy],sample_weight=np.tile(weight,2))
    return net
def infer(model,x):
    shape=x.shape[:-1]
    f=x.reshape(-1,x.shape[-1])
    d=(model.predict(f)-model.predict(mirror(f)))*.5
    return np.clip(d.reshape(shape),-90,90).astype(np.float32)
def evaluate(y,p):
    e=np.abs(y-p)
    return {'mae':float(e.mean()),'within20':float(np.mean(e<=20))}
def train(datadir,sets):
    x,y,ids=collect(datadir,sets)
    rooms,rg=np.unique([g.split('_mix')[0] for g in ids],return_inverse=True)
    mixes,mg=np.unique(ids,return_inverse=True)
    assert len(rooms)==9 and len(x)==len(y)
    assert np.isfinite(x).all() and np.isfinite(y).all()
    oof=np.full(len(y),np.nan,np.float32)
    direct=np.degrees(np.arcsin(np.clip(x[:,0],-1,1)))
    for i,(fit,check) in enumerate(GroupKFold(3).split(x,groups=rg)):
        assert not set(rg[fit])&set(rg[check])
        model=learn(x,y,rg,mg,fit)
        oof[check]=infer(model,x[check])
        print('held angle',i,len(fit),len(check),evaluate(y[check],oof[check]),flush=True)
    assert np.isfinite(oof).all()
    rooms_result=[]
    for k,name in enumerate(rooms):
        s=rg==k
        rooms_result.append(dict(room=name,n=int(s.sum()),physical=evaluate(y[s],direct[s]),regressor=evaluate(y[s],oof[s])))
    report=dict(rooms=rooms_result,n_single=len(x),anchor=evaluate(y,direct),regressor=evaluate(y,oof),n_mixes=len(mixes))
    reg=learn(x,y,rg,mg,np.arange(len(x)))
    return reg,report
