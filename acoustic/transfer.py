"""Additional, exploratory ReCoOP range comparison after the fold3 room check.
Re-use exactly the same 15 percent and single-active-class guard without threshold selection.
"""
from pathlib import Path
import sys,os,argparse,joblib,json
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
import numpy as np
import acoustic_distance as ad
from calibrate import decode
from recmetrics import load_truth,score_arrays
from evaluate import writecsv,POLICIES,METS
from stereo_seld.paired_compare import scores

def identity(a):
    proof=json.loads((a.root/'acoustic/diagnostic.json').read_bytes())
    assert proof['fraction']==ad.FRACTION==.15 and proof['supports_further_study']
    assert proof['manifest']==ad.MANIFEST==ad.digest(a.feat_dir/'split_manifest.json')
    assert proof['cal_views_sha256']==ad.digest(a.root/'out/cal_views.npy')
    return dict(protocol='acoustic-f15',exploratory=True,fold=3,manifest=ad.MANIFEST,
       fraction=ad.FRACTION,variants=['Temporal','AcousticTemporal','Moment','AcousticMoment'],
       source=ad.digest(Path(__file__)),diagnostic=ad.digest(a.root/'acoustic/diagnostic.json'),
       estimate_source=ad.digest(Path(ad.__file__)),scale_lock=ad.digest(a.root/'range_followup/locked.json'))
def train(a):
    proof=identity(a)
    rooms,(x,y,_,room,mix,*_)=ad._collect(a.feat_dir,a.root/'out')
    net=HistGradientBoostingRegressor(loss='absolute_error',learning_rate=.09,max_iter=42,max_depth=3,
                max_leaf_nodes=7,min_samples_leaf=128,max_bins=64,l2_regularization=3.,
                early_stopping=False,random_state=ad.SEED)
    net.fit(x,y,sample_weight=ad._weights(y,room,mix))
    low,high=np.quantile(x,[.005,.995],axis=0)
    assert len(rooms)==9
    a.dest.mkdir(parents=True,exist_ok=True)
    if (a.dest/'locked.json').exists():raise ValueError('already frozen')
    joblib.dump((net,low,high),a.dest/'estimator.joblib',compress=3)
    proof.update(training_rows=len(x),model=ad.digest(a.dest/'estimator.joblib'))
    with (a.dest/'locked.json').open('x') as f:json.dump(proof,f,indent=2)
    print('Frozen on training fold',len(x),ad.digest(a.dest/'locked.json'),flush=True)
def test(a):
    lock=json.loads((a.dest/'locked.json').read_bytes())
    assert lock.pop('model')==ad.digest(a.dest/'estimator.joblib') and lock.pop('training_rows')>0
    assert identity(a)==lock
    net,low,high=joblib.load(a.dest/'estimator.joblib')
    c=json.loads((a.feat_dir/'split_manifest.json').read_bytes())['splits']['dev_test']
    assert len(c)==13786 and all(v['fold']==4 for v in c)
    root=a.root
    v=np.load(root/'out/test_views.npy',mmap_mode='r')
    z=np.load(root/'context/test_views.npy',mmap_mode='r')
    assert np.load(root/'out/test_done.npy').all() and np.load(root/'context/test_done.npy').all()
    active,az,dist=decode(v,'Temporal',{})
    scale=json.loads((root/'range_followup/locked.json').read_bytes())['estimated']['scale']
    d2=decode(z,'Temporal',{})[2]*scale
    raw=np.load(a.feat_dir/'feats_dev_test.npy',mmap_mode='r')
    assert raw.shape==(13786,7,251,64)
    solo=active.sum(2)==1
    estimate=np.zeros(solo.shape)
    trust=np.zeros_like(solo)
    for start in range(0,len(c),48):
        sl=slice(start,start+48)
        mask=solo[sl]
        if mask.any():
            vals=ad._windows(raw[sl])[mask]
            estimate[sl][mask]=net.predict(vals)
            trust[sl][mask]=((vals<low)|(vals>high)).sum(1)<=3
    del raw
    assert (estimate[trust]>0).all() and not (trust&~solo).any()
    print('single',int(solo.sum()),'trusted single',int(trust.sum()),flush=True)
    def blend(pred):
        out=pred.copy()
        i,t,k=np.nonzero(active&trust[:,:,None])
        out[i,t,k]=.85*pred[i,t,k]+.15*estimate[i,t]
        return out
    truth=load_truth(c,a.data_root)
    assert len(truth.keys)==78 and len(truth.cells)==935869
    weights=np.vstack([np.ones(78),np.random.default_rng(202503).multinomial(78,np.ones(78)/78,size=2000)])
    rows=[];pairs=[];points={}
    for name,d in [('Author',None),('Temporal',dist),('Moment',d2),('AcousticTemporal',blend(dist)),('AcousticMoment',blend(d2))]:
        for policy in POLICIES:
            pred=decode(v,'Author',{}) if d is None else (active,az,d)
            keys,st=score_arrays(truth,*pred,policy)
            if name.startswith('Acoustic'):
                np.savez_compressed(a.dest/(name+'_'+policy+'.npz'),keys=keys,stats=st)
            else:
                ref=root/('range_followup' if name=='Moment' else 'out/audit')/(name+'_'+policy+'.npz')
                with np.load(ref) as f:
                    np.testing.assert_array_equal(f['stats'],st)
                    np.testing.assert_array_equal(f['keys'],keys)
            pt=scores((weights@st.reshape(78,-1)).reshape(-1,8,13))
            points[name,policy]=pt
            rows.append(dict(variant=name,policy=policy,**{k:float(v[0]) for k,v in pt.items()}))
            print(rows[-1],flush=True)
            if name.startswith('Acoustic'):
                for other in ['Author',name[8:]]:
                    for metric in METS:
                        delta=pt[metric]-points[other,policy][metric]
                        l,u=np.nanpercentile(delta[1:],[2.5,97.5])
                        pairs.append(dict(variant=name,vs=other,policy=policy,metric=metric,diff=delta[0],lower=l,upper=u,draws=2000,seed=202503))
    writecsv(a.dest/'paired.csv',pairs)
    writecsv(a.dest/'summary.csv',rows)
    (a.dest/'complete').write_text(ad.digest(a.dest/'locked.json'))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('root','dest','feat-dir'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--data-root',type=Path)
    p.add_argument('--stage',choices=['fit','test'],required=True)
    a=p.parse_args()
    assert (a.stage=='test')==(a.data_root is not None)
    with threadpool_limits(limits=5,user_api='openmp'),threadpool_limits(limits=1,user_api='blas'):
        (train if a.stage=='fit' else test)(a)
