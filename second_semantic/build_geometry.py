"""Rebuild the frozen speech-independent geometry for the follow-up without reference labels."""
from pathlib import Path
import argparse,hashlib,os,json,joblib,shutil
import numpy as np
from threadpoolctl import threadpool_limits
from calibrate import decode
from shift_protocol import combine
from acoustic_distance import _windows
from fit_semantic import sha

def build(a):
    a.work.mkdir(exist_ok=True,parents=True)
    check=json.loads((a.flags/'restore-match.json').read_bytes())['bytes_verified']
    views=a.cache/'out/test_views.npy'
    assert sha(views)==check['out/test_views.npy'] and np.load(a.cache/'out/test_done.npy').all()
    prior=json.loads((a.flags/'acoustic-lock.json').read_bytes())
    assert sha(a.flags/'range-lock.json')==prior['scale_lock'] and sha(a.flags/'estimator.joblib')==prior['model']
    scale=json.loads((a.flags/'range-lock.json').read_bytes())['estimated']['scale']
    assert prior['fraction']==.15
    net,low,high=joblib.load(a.flags/'estimator.joblib')
    assert sha(a.shift/'shift_identity.json')==json.loads((a.flags/'shift_lock.json').read_bytes())['shifted_identity']
    assert np.load(a.shift/'test_done.npy').all()
    shifted=a.work/'time.npy'
    src=a.shift/'test_views.npy'
    if not shifted.exists():
        shutil.copyfile(src,shifted.with_suffix('.copy'))
        shifted.with_suffix('.copy').replace(shifted)
    assert sha(shifted)==sha(src)
    print('Verified original and shifted arrays',flush=True)
    x=np.load(views,mmap_mode='r')
    z=np.load(shifted,mmap_mode='r')
    raw=np.load(a.features/'feats_dev_test.npy',mmap_mode='r')
    assert x.shape==z.shape==(13786,2,50,13,5) and raw.shape==(13786,7,251,64)
    n=len(x)
    active=np.zeros((n,50,13),bool)
    angle,meter=(np.empty(active.shape,np.float32) for _ in range(2))
    estimate=np.zeros((n,50),float)
    trust=np.zeros(estimate.shape,bool)
    for i in range(0,n,48):
        s=slice(i,i+48)
        active[s],angle[s],_=decode(x[s],'Temporal',{})
        meter[s]=decode(combine(x[s],z[s]),'Temporal',{})[2]*scale
        fb=_windows(raw[s])
        y=fb.reshape(-1,fb.shape[-1])
        estimate[s]=net.predict(y).reshape(-1,50)
        trust[s]=(((y<low)|(y>high)).sum(1)<=3).reshape(-1,50)
        if i%2400==0:print('Prepared',i,'/',n,flush=True)
    assert (estimate[trust]>0).all()
    for v in (angle,meter,estimate):assert np.isfinite(v).all()
    save=a.work/'geometry.npz'
    np.savez(save,base=active,angle=angle,meter=meter,estimate=estimate,trust=trust)
    proof={'geometry':sha(save),'shift':sha(shifted),'cache':sha(views),'scale':scale,'model':prior['model']}
    (a.work/'geometry.json').write_text(json.dumps(proof,indent=2))
    print('Geometry ready',proof,flush=True)

def acoustic_distance(active,meter,estimate,trust):
    out=meter.copy()
    one=active.sum(2)==1
    i,t,k=np.nonzero(active&(trust&one)[:,:,None])
    out[i,t,k]=.85*meter[i,t,k]+.15*estimate[i,t]
    return out

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('cache','shift','features','work','flags'):ap.add_argument('--'+name,type=Path,required=True)
    with threadpool_limits(limits=3):build(ap.parse_args())
