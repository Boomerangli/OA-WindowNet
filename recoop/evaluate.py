"""ReCoOP frozen evaluation. All extra stages are fitted using fold3 alone.

The final variant is declared before scoring. Keep all negative outcomes.
This also writes standalone per-cluster counts for independent checks.
"""
import csv
import hashlib
import json
import argparse
from pathlib import Path
import time
import joblib
import numpy as np
from calibrate import fit,decode,MODES
from recmetrics import load_truth,score_arrays
from refine import fit_refiner,refine
from activity import fit_activity,select_activity
from stereo_seld.paired_compare import scores

VARIANTS=MODES+['Refined','Complete']
POLICIES=['full_50_frames','official_compat']
METS=['f20_pct','doae_deg','diste_m','rde_ratio']

def writecsv(path,rows):
    with path.open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def jsonable(z):
    if isinstance(z,np.ndarray):return z.tolist()
    if isinstance(z,np.generic):return z.item()
    raise TypeError(type(z).__name__)

def hashfile(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()

def train(args,clips):
    if not all(c['fold']==3 for c in clips):raise ValueError('Calibration is fold3 only')
    assert np.load(args.folder/'cal_done.npy').all()
    views=np.load(args.folder/'cal_views.npy',mmap_mode='r')
    assert views.shape==(len(clips),2,50,13,5)
    truth=load_truth(clips,args.data_root)
    cfg=fit(views,truth)
    print('Fitted simple rules on',len(clips),'training clips',flush=True)
    start=time.monotonic()
    refiner=fit_refiner(views,truth,cfg)
    print('Spatial calibration done',time.monotonic()-start,flush=True)
    activity=fit_activity(views,truth,cfg)
    print('Activity calibration done',time.monotonic()-start,flush=True)
    locks=dict(calibration=cfg,manifest=hashfile(args.manifest),cal_views=hashfile(args.folder/'cal_views.npy'),
               folds=[3],n_cal=len(clips),n_clusters=len(truth.keys),variants=VARIANTS,primary="Complete")
    for k,obj in [('spatial',refiner),('events',activity)]:
        if isinstance(obj,dict) and 'diagnostics' in obj:locks[k]=obj['diagnostics']
    locks['event_selection']={k:activity[k] for k in ('blend','cutoff','candidates','train_groups','valid_groups')}
    file=args.folder/'fitted.joblib'
    joblib.dump((cfg,refiner,activity),file,compress=3)
    locks['model_sha256']=hashfile(file)
    lock=args.folder/'frozen.json'
    lock.write_text(json.dumps(locks,ensure_ascii=False,indent=2,default=jsonable),encoding='utf8')
    print("Frozen before fold4 scoring",hashfile(lock),flush=True)

def variants(views,cfg,refiner,activity):
    for m in MODES:
        yield m,decode(views,m,cfg)
    act,a,d=refine(views,cfg,refiner)
    yield 'Refined',(act,a,d)
    yield 'Complete',(select_activity(views,cfg,activity),a,d)

def test(args,clips):
    folder=args.folder
    p=json.loads((folder/'frozen.json').read_text())
    assert p['manifest']==hashfile(args.manifest) and p['folds']==[3]
    assert p['model_sha256']==hashfile(folder/'fitted.joblib')
    # Read only the artifact generated locally in the trusted fitting step.
    cfg,refiner,activity=joblib.load(folder/'fitted.joblib')
    assert all(c['fold']==4 for c in clips) and len(clips)==13786
    if not (folder/'views-complete').exists() or not np.load(folder/'test_done.npy').all():
        raise ValueError('Missing predictions')
    x=np.load(folder/'test_views.npy',mmap_mode='r')
    assert x.shape==(len(clips),2,50,13,5)
    truth=load_truth(clips,args.data_root)
    assert len(truth.cells)==935869 and len(truth.keys)==78
    n=len(truth.keys)
    weights=np.vstack([np.ones(n),np.random.default_rng(202503).multinomial(n,np.ones(n)/n,size=2000)])
    summary=[];classwise=[];interval=[];common=[];rooms=[]
    pooled={}
    masks={}
    totals={}
    root=folder/'audit'
    root.mkdir(exist_ok=True)
    for m,(active,a,d) in variants(x,cfg,refiner,activity):
        assert np.isfinite(a).all() and np.isfinite(d).all() and active.dtype==np.bool_
        for policy in POLICIES:
            keys,s=score_arrays(truth,active,a,d,policy)
            np.savez_compressed(root/(m+'_'+policy+'.npz'),keys=keys,stats=s)
            aggregate=s.sum(0)
            totals[m,policy]=aggregate
            np.testing.assert_array_equal(aggregate[0]+aggregate[2],aggregate[4])
            if policy=='full_50_frames':
                assert int((aggregate[4]+aggregate[3]).sum())==935869
            expansions=(weights@s.reshape(n,-1)).reshape(-1,8,13)
            pts=scores(expansions)
            pooled[m,policy]=pts
            row=dict(variant=m,policy=policy,nclips=len(clips),nclusters=n,**{k:v[0] for k,v in pts.items()})
            summary.append(row)
            print(row,flush=True)
            each=scores(aggregate.T[:,:,None])
            for k in range(13):
                classwise.append(dict(variant=m,policy=policy,class_id=k,**{k1:v[k] for k1,v in each.items()},
                                      tp=aggregate[0,k],fp=aggregate[1,k],spatial=aggregate[2,k],fn=aggregate[3,k],
                                      matched=aggregate[4,k]))
            for name in sorted(set(c['cluster_id'].split('_mix')[0] for c in clips)):
                mask=np.array([s0.split('_mix')[0]==name for s0 in keys])
                stat=scores(s[mask].sum(axis=0,keepdims=True))
                rooms.append(dict(variant=m,policy=policy,room=name,**{k:v[0] for k,v in stat.items()}))
    for policy in POLICIES:
        common_mask=np.logical_and.reduce([totals[m,policy][4]>0 for m in VARIANTS])
        for m in VARIANTS:
            sc=scores(totals[m,policy][:,common_mask][None])
            common.append(dict(variant=m,policy=policy,n_common=int(common_mask.sum()),
                               class_ids=' '.join(map(str,np.flatnonzero(common_mask))),
                               doae_deg=sc['doae_deg'][0],rde_ratio=sc['rde_ratio'][0]))
        pairs=[(m,'Author') for m in VARIANTS[1:]]+list(zip(VARIANTS[2:],VARIANTS[1:-1]))
        for model,reference in pairs:
            for k in METS:
                delta=pooled[model,policy][k]-pooled[reference,policy][k]
                lo,hi=np.nanpercentile(delta[1:],[2.5,97.5])
                interval.append(dict(variant=model,vs=reference,policy=policy,metric=k,diff=delta[0],
                                     lower=lo,upper=hi,draws=2000,seed=202503))
    for f,rows in [('summary',summary),('classwise',classwise),('paired',interval),('common',common),('rooms',rooms)]:
        writecsv(root/(f+'.csv'),rows)
    (root/'complete').write_text(hashfile(folder/'frozen.json'))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for k in ('folder','data-root','manifest'):
        parser.add_argument('--'+k,type=Path,required=True)
    parser.add_argument('--stage',choices=['fit','test'],required=True)
    a=parser.parse_args()
    sets=json.loads(a.manifest.read_text())['splits']
    if a.stage=='fit':
        train(a,sets['inner_val']+sets['inner_train'][::8])
    else:test(a,sets['dev_test'])
