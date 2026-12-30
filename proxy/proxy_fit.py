"""Nested room-wise cross-fitting. Only fold3 data enter training and rule selection."""
import json,sys,time,argparse,joblib
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
import learn_confidence as lc
from make_proxy import MANIFEST,sha,safe_file,msg,calibrated_data
from sector_runs import assign
from proxy_truth import merge
from decision import activity,estimate,all_raw,GRID,ABLATIONS,NAMES
from recmetrics import score_arrays
from refine import _subset
from stereo_seld.paired_compare import scores

def value(m):
    return {k:float(v[0]) for k,v in scores(m[None]).items()}

def sources():
    names=['make_proxy.py','augment.py','proxy_truth.py','sector_runs.py','sector_head.py',
           'mix_features.py','decision.py','learn_confidence.py','proxy_fit.py','proxy_infer.py']
    return {n:sha(Path(__file__).with_name(n)) for n in names}
def projected(views,sector,split,a,truth):
    # For outer fold i, use a one-group head from j on k and from k on j.
    # This prevents the outer held room's labels entering inner features.
    shape=(len(views),50,13,37)
    out=np.empty(shape,np.float16)
    prob=np.full(shape[:-1],np.nan,np.float32)
    levels=all_raw(views)
    folds=[]
    for k in range(3):
        valid=np.flatnonzero(split==k)
        fit=np.flatnonzero(split!=k)
        assert not set(truth.cluster[fit])&set(truth.cluster[valid])
        inner=np.empty((len(fit),50,13,37),np.float16)
        covered=np.zeros(len(fit),bool)
        for origin in sorted(set(range(3))-{k}):
            remain=np.flatnonzero(split!=origin)
            take=split[remain]!=k
            dest=np.searchsorted(fit,remain[take])
            assert not covered[dest].any() and np.array_equal(fit[dest],remain[take])
            inner[dest]=sector['single'+str(origin)][take]
            covered[dest]=True
        assert covered.all()
        held=sector['leave'+str(k)]
        assert len(held)==len(valid)
        out[valid]=held
        model=lc.fit(views[fit],_subset(truth,fit),levels[fit,...,2],inner,seed=202700+k)
        prob[valid]=lc.predict(model,views[valid],levels[valid,...,2],held)
        folds.append(dict(held=k,n_fit=len(fit),n_valid=len(valid),n_mixed_training_cells=model['rows'],
                          positives=model['positives'],rooms=truth.keys[np.unique(truth.cluster[valid])].tolist()))
        msg('Outer fold completed',folds[-1])
        del inner,model
    assert np.isfinite(prob).all()
    return levels,prob,out,folds
def choose(truth,split,components,conf,post):
    angles=estimate(components,components[...,2],post)
    rooms=[np.unique(truth.cluster[split==i]) for i in range(3)]
    trials=[]
    for index,config in enumerate(GRID):
        active=activity(components,conf,config)
        adjusted=angles[config[:2]]
        _,mat=score_arrays(truth,active,adjusted,components[...,4])
        point=value(mat.sum(0))
        folds=[value(mat[ids].sum(0))['f20_pct'] for ids in rooms]
        trial=dict(number=index,config=list(config),scores=point,held_group_f20=folds,activity=int(active.sum()))
        if not trials:
            baseline=point;start=folds
        hits=sum(v>=z for v,z in zip(folds,start))
        gain=point['f20_pct']-baseline['f20_pct']
        # The synthetic scenes are a stress test. Do not choose a large
        # deterioration in either position metric to gain extra detections.
        ok=(gain>=.15 and hits>=2 and point['doae_deg']<=baseline['doae_deg']+.10 and
            point['rde_ratio']<=baseline['rde_ratio']+.005 and point['valid_loc_classes']>=baseline['valid_loc_classes'])
        trial.update(gain=gain,nonnegative_groups=hits,eligible=bool(ok or index==0))
        trials.append(trial)
    best=max([v for v in trials if v['eligible']],key=lambda x:(x['gain'],-x['number']))
    return best,trials

def run(a):
    groups=calibrated_data(a)
    clips=groups['cal'];del groups
    labels,split=assign(clips)
    plan=json.loads((a.out/'mixtures.json').read_bytes())
    assert all(i==r['a'] and split[i]==split[r['b']] for i,r in enumerate(plan))
    assert sorted(r['b'] for r in plan)==list(range(5051))
    truth=merge(clips,plan,a.data_root)
    assert np.array_equal(labels,truth.keys[truth.cluster])
    spec=json.loads((a.out/'sector/spec.json').read_bytes())
    assert spec['head']==sha(Path(__file__).with_name('sector_head.py'))
    assert len(spec['group_rooms'])==3 and len(set().union(*[set(v) for v in spec['group_rooms']]))==9
    conf=json.loads((a.out/'mix_complete.json').read_bytes())
    assert conf['sha256']==sha(a.work/'mix_views.npy')
    views=np.load(a.work/'mix_views.npy',mmap_mode='r')
    assert views.shape==(5051,3,2,50,13,5)
    fields={}
    ss=json.loads((a.out/'sector/proxy_outputs.json').read_bytes())
    for key,h in ss.items():
        f=a.work/(key+'_sector.npy')
        assert h==sha(f)
        fields[key]=np.load(f,mmap_mode='r')
    assert len(fields)==6
    msg('Training on stress mixtures',len(clips),len(truth.cells))
    with threadpool_limits(limits=4):
        components,probability,oof,folds=projected(views,fields,split,a,truth)
        best,trials=choose(truth,split,components,probability,oof)
        safe_file(a.out/'rule_selection.json',dict(trials=trials,best=best,folds=folds))
        msg('Training-side rule',best)
        model=lc.fit(views,truth,components[...,2],oof,seed=202703)
        ck=a.out/'confidence.joblib'
        joblib.dump(model,ck,compress=3)
    params={key:list(val) for key,val in ABLATIONS.items()}
    params['Selected']=list(best['config'])
    lock=dict(manifest=MANIFEST,folds=[3],n_cal=5051,groups=spec['group_rooms'],primary='Selected',
              nonoverlap=True,plan_sha256=sha(a.out/'mixtures.json'),source=sources(),
              confidence=sha(ck),fit_rows=model['rows'],sector=sha(a.out/'sector/all.pt'),
              selection=sha(a.out/'rule_selection.json'),parameters=params,
              exploratory=True,score_selection='proxy_full_50_frames',variants=NAMES)
    safe_file(a.out/'locked.json',lock)
    msg('FROZEN',sha(a.out/'locked.json'),params)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('manifest','work','out','data-root'):p.add_argument('--'+key,type=Path,required=True)
    run(p.parse_args())
