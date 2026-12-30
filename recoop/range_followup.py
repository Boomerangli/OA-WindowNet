"""Exploratory follow-up after the primary ReCoOP run. Not a new independent test set.

Use Temporal activity and direction. Estimate range from both temporal contexts.
The single global variance is estimated from fold3, not optimized on fold4.
"""
import argparse,hashlib,json,sys,os
from pathlib import Path
import numpy as np
from evaluate import hashfile,jsonable,writecsv,POLICIES,METS
from calibrate import decode,dense
from recmetrics import load_truth,score_arrays
from stereo_seld.paired_compare import scores
SOURCE='bcaac1f948d8d38b7ac22100f8da18b57c4f380acfdc3828c0f59f114334f3bf'
NAMES=['Author','Temporal','Decoupled','Moment']
def variance(active,meters,truth):
    """Estimate log-error dispersion with equal clip weights within each class, equal class weights."""
    _,target,count=dense(truth)
    if meters.shape!=count.shape or active.shape!=count.shape:raise ValueError('wrong shape')
    good=active&(count==1)&(target>0)&(meters>0)&np.isfinite(meters)
    if not np.any(good):raise ValueError('empty calibration')
    ratios=np.zeros_like(meters,dtype='float64')
    ratios[good]=np.log(target[good].astype('float64')/meters[good])
    counts=good.sum(axis=1)
    parts=[]
    for k in range(13):
        take=counts[:,k]>0
        if not take.any():continue
        z=ratios[take,:,k]
        n=counts[take,k]
        parts.append(dict(class_id=k,n_clips=int(take.sum()),frames=int(n.sum()),
                          avg=float((z.sum(1)/n).mean()),second=float(((z*z).sum(1)/n).mean())))
    m1=np.mean([p['avg'] for p in parts]);m2=np.mean([p['second'] for p in parts])
    v=float(max(0,m2-m1*m1))
    return dict(variance=v,log_mean=float(m1),scale=float(np.exp(-1.5*v)),support=parts)
def arrays(root,stage):
    n=5051 if stage=='cal' else 13786
    for sub in ('out','context'):
        folder=root/sub
        done=np.load(folder/(stage+'_done.npy'))
        if done.shape!=(n,) or not (done==1).all():raise ValueError('incomplete')
        x=np.load(folder/(stage+'_views.npy'),mmap_mode='r')
        if x.shape!=(n,2,50,13,5):raise ValueError('wrong prediction shape')
        if stage=='cal' and hashfile(folder/'cal_views.npy')!=json.loads((folder/'frozen.json').read_bytes())['cal_views']:
            raise ValueError('calibration cache changed')
        yield x
def views(x,z):
    active,angle,_=decode(x,'Temporal',{})
    _,_,meters=decode(z,'Temporal',{})
    if not (np.isfinite(meters).all() and np.isfinite(angle).all()):raise ValueError('nonfinite')
    return active,angle,meters
def provenance(root):
    files=['out/frozen.json','context/frozen.json','context/shift_lock.json']
    return dict(fold=3,manifest=SOURCE,selected='Moment',exploratory=True,source=hashfile(Path(__file__)),
                locks={f:hashfile(root/f) for f in files})
def fit(args,splits):
    clips=splits['inner_val']+splits['inner_train'][::8]
    assert len(clips)==5051 and all(c['fold']==3 for c in clips)
    active,_,m=views(*arrays(args.root,'cal'))
    result=variance(active,m,load_truth(clips,args.data_root))
    lock=provenance(args.root)
    lock['estimated']=result
    args.dest.mkdir(exist_ok=True,parents=True)
    with (args.dest/'locked.json').open('x') as f:json.dump(lock,f,indent=2,allow_nan=False)
    print('locked exploratory scale',result['scale'],'variance',result['variance'],hashfile(args.dest/'locked.json'))
def evaluate(args,splits):
    proof=json.loads((args.dest/'locked.json').read_bytes())
    scale=proof.pop('estimated')['scale']
    assert proof==provenance(args.root) and 0<scale<=1
    clips=splits['dev_test']
    assert len(clips)==13786 and all(c['fold']==4 for c in clips)
    x,z=arrays(args.root,'test')
    truth=load_truth(clips,args.data_root)
    assert len(truth.keys)==78 and len(truth.cells)==935869
    active,az,d=views(x,z)
    def rows():
        yield 'Author',decode(x,'Author',{})
        yield 'Temporal',decode(x,'Temporal',{})
        yield 'Decoupled',(active,az,d)
        yield 'Moment',(active,az,d*scale)
    res=[];delta=[];matrices={};classwise=[]
    n=len(truth.keys)
    w=np.vstack([np.ones(n),np.random.default_rng(202503).multinomial(n,np.ones(n)/n,size=2000)])
    for name,p in rows():
        for policy in POLICIES:
            keys,s=score_arrays(truth,*p,policy)
            if name in NAMES[:2]:
                with np.load(args.root/'out/audit'/(name+'_'+policy+'.npz')) as ref:
                    np.testing.assert_array_equal(keys,ref['keys'])
                    np.testing.assert_array_equal(s,ref['stats'])
            else:
                np.savez_compressed(args.dest/(name+'_'+policy+'.npz'),keys=keys,stats=s)
            points=scores((w@s.reshape(n,-1)).reshape(-1,8,13))
            matrices[name,policy]=points
            line=dict(variant=name,policy=policy,**{k:float(v[0]) for k,v in points.items()})
            res.append(line);print(json.dumps(line))
            a=s.sum(0)
            byclass=scores(a.T[:,:,None])
            for i in range(13):
                classwise.append(dict(variant=name,policy=policy,class_id=i,**{k:v[i] for k,v in byclass.items()},
                   tp=a[0,i],fp=a[1,i],spatial=a[2,i],fn=a[3,i],matched=a[4,i]))
            for ref in NAMES[:NAMES.index(name)]:
                for metric in METS:
                    diff=points[metric]-matrices[ref,policy][metric]
                    lo,hi=np.nanpercentile(diff[1:],[2.5,97.5])
                    delta.append(dict(variant=name,vs=ref,policy=policy,metric=metric,diff=diff[0],
                        lower=lo,upper=hi,draws=2000,seed=202503))
    for key,records in (('summary',res),('paired',delta),('classwise',classwise)):
        writecsv(args.dest/(key+'.csv'),records)
    (args.dest/'complete').write_text(hashfile(args.dest/'locked.json'))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','manifest','dest','data-root'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--stage',choices=['fit','test'],required=True)
    a=p.parse_args()
    assert hashfile(a.manifest)==SOURCE
    sets=json.loads(a.manifest.read_bytes())['splits']
    if a.stage=='fit':fit(a,sets)
    else:evaluate(a,sets)
