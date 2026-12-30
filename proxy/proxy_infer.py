"""Anonymous forward pass. No dataset split, identifier, or reference-label file is consumed.
Only a new event, without a stored Routed distance, needs a distance estimate from the teachers.
"""
import numpy as np
from pathlib import Path
import argparse,json,joblib,time
from threadpoolctl import threadpool_limits
from make_proxy import sha,msg,safe_file
from proxy_fit import sources
from decision import raw,estimate,activity,NAMES
from score_semantic import sparse
import energy_adapt,range_teacher,learn_confidence

def run(a):
    lock=json.loads((a.out/'locked.json').read_bytes())
    assert lock['source']==sources() and lock['primary']=='Selected'
    assert lock['confidence']==sha(a.out/'confidence.joblib')
    teacher=joblib.load(a.out/'confidence.joblib')
    proof=json.loads((a.upstream/'router/predicted.json').read_bytes())
    assert sha(a.work/'Routed.npz')==proof['files']['Routed']
    current,angle,metres=sparse(a.work/'Routed.npz')
    # Cross-check the actual common decision mask of this run, not the archived prediction count.
    np.testing.assert_array_equal(current, sparse(a.work/'Track.npz')[0])
    baseline_path=a.cache/'out/test_views.npy'
    levels_path=a.work/'test_views.npy'
    spectrum_path=a.work/'sector_test.npy'
    assert sha(baseline_path)==json.loads(a.proof.read_bytes())['bytes_verified']['out/test_views.npy']
    assert sha(levels_path)==json.loads((a.out/'test_complete.json').read_bytes())['sha256']
    spec=json.loads((a.out/'sector/test_scores.json').read_bytes())
    assert sha(spectrum_path)==spec['sha256'] and spec['state']==lock['sector']
    x=np.load(baseline_path,mmap_mode='r')
    added=np.load(levels_path,mmap_mode='r')
    field=np.load(spectrum_path,mmap_mode='r')
    n=len(x)
    assert n==13786 and added.shape==(n,2,2,50,13,5) and field.shape==(n,50,13,37)
    active={k:np.empty_like(current) for k in NAMES}
    az={k:np.empty_like(angle) for k in NAMES}
    raw_range=np.empty_like(metres)
    for i in range(0,n,96):
        s=slice(i,i+96)
        v=np.concatenate((x[s,None],added[s]),axis=1)
        f=raw(v)
        np.testing.assert_array_equal(f[...,0]>.5,current[s])
        raw_range[s]=f[...,4]
        q=learn_confidence.predict(teacher,v,f[...,2],field[s])
        ref=np.where(current[s],angle[s],f[...,2])
        directions=estimate(f,f[...,2],field[s],use_prior=ref)
        for label in NAMES:
            config=lock['parameters'][label]
            active[label][s]=activity(f,q,config)
            az[label][s]=directions[tuple(config[:2])]
        if i%1920==0:msg('Event rules processed',i,n)
    np.testing.assert_array_equal(active['Window'],current)
    new=np.logical_or.reduce(list(active.values()))&~current
    physical=np.load(a.features/'feats_dev_test.npy',mmap_mode='r')
    assert physical.shape==(n,7,251,64)
    p1=a.upstream/'energy/energy.joblib'
    p2=a.upstream/'validation/range.joblib'
    assert sha(p1)==json.loads((a.upstream/'energy/locked.json').read_bytes())['estimator']
    assert sha(p2)==json.loads((a.upstream/'validation/range_validation.json').read_bytes())['checkpoint_sha256']
    low,high=joblib.load(p1),joblib.load(p2)
    ds,ok_s=energy_adapt.predict(low,physical,new)
    df,ok_f=range_teacher.predict(high,physical,new)
    assert ok_s.sum()==ok_f.sum()==new.sum()
    routes=json.loads((a.upstream/'router/locked.json').read_bytes())['routes']
    assert routes=={'isolated':'subset_energy','overlap':'teacher_80'}
    record=dict(lock=sha(a.out/'locked.json'),sector_score=spec['sha256'],variants={})
    for label in NAMES:
        on=active[label]
        enabled=on&~current
        d=metres.copy()
        d[enabled]=.25*raw_range[enabled]+.75*np.where(on.sum(2,keepdims=True)>1,df,ds)[enabled]
        assert np.isfinite(d).all() and (d>=0).all() and np.isfinite(az[label]).all()
        ix=np.flatnonzero(on).astype(np.int32)
        dst=a.work/(label+'.npz')
        np.savez(dst,indices=ix,azimuth=az[label].flat[ix],meters=d.flat[ix])
        record['variants'][label]=dict(sha256=sha(dst),predictions=len(ix),inserted=int(enabled.sum()),removed=int((current&~on).sum()))
        msg(label,record['variants'][label])
    safe_file(a.out/'predicted.json',record)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('out','features','upstream','cache','work','proof'):p.add_argument('--'+k,type=Path,required=True)
    with threadpool_limits(limits=4):run(p.parse_args())
