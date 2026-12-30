"""Second ReCoOP distance study. Selection is made only with the nine training rooms.
The geometry, activity predictions and acoustic baseline used for the evaluation were frozen separately.
"""
from pathlib import Path
import argparse,json,hashlib,os,time,joblib,csv
import numpy as np
from energy_adapt import fit,predict
from score_semantic import METRICS,POLICIES,sha,write,sparse
from recmetrics import load_truth,score_arrays
from stereo_seld.paired_compare import scores
MANIFEST='bcaac1f948d8d38b7ac22100f8da18b57c4f380acfdc3828c0f59f114334f3bf'
METHODS=('AcousticMoment','Joint')
def inputs(a):
    path=a.features/'split_manifest.json'
    assert sha(path)==MANIFEST
    splits=json.loads(path.read_bytes())['splits']
    x=np.empty((5051,7,251,64),np.float32)
    y=np.empty((5051,50,6,4,13),np.float32)
    clips=[]
    for name,step in [('inner_val',1),('inner_train',8)]:
        rows=splits[name][::step]
        sl=slice(len(clips),len(clips)+len(rows))
        for dest,kind in ((x,'feats'),(y,'labels')):
            raw=np.load(a.features/(kind+'_'+name+'.npy'),mmap_mode='r')
            dest[sl]=raw[::step]
        clips.extend(rows)
    assert len(clips)==5051 and all(c['fold']==3 for c in clips)
    labels=[c['cluster_id'] for c in clips]
    return x,y,[t.split('_mix')[0] for t in labels],labels
def source():
    base=Path(__file__).resolve().parent
    return {'energy_adapt.py':sha(base/'energy_adapt.py'),
            'transfer_energy.py':sha(base/'transfer_energy.py'),
            'rules.py':sha(base.parent/'second_semantic'/'rules.py')}
def gate(report):
    # One fixed blend, activated only if room and class checks both favor it against a constant per class.
    out={}
    for name,group in [('rooms',report['equal_room_mean']),('pooled',report['pooled']['all'])]:
        for k in ('macro_rde','macro_mae_m'):
            out[name+'_'+k]=bool(group['energy'][k]<group['class_median'][k])
    return out
def train(a):
    a.dest.mkdir(exist_ok=True)
    assert not (a.dest/'locked.json').exists()
    print(time.strftime('%T'),'loading fold3',flush=True)
    x,y,rooms,mixes=inputs(a)
    print(time.strftime('%T'),'fit',x.shape,len(set(rooms)),len(set(mixes)),flush=True)
    model,report=fit(x,y,rooms,mixes,seed=202512)
    joblib.dump(model,a.dest/'energy.joblib',compress=3)
    p=a.dest/'room_validation.json'
    p.write_text(json.dumps(report,indent=2,allow_nan=False))
    checks=gate(report)
    lock=dict(folds=[3],manifest=MANIFEST,n_cal=5051,primary='EnergyJoint',source=source(),
          heads=['EnergyAcousticMoment','EnergyJoint'],room_gates=checks,
          mix=.5 if all(checks.values()) else 0.,audit=sha(p),estimator=sha(a.dest/'energy.joblib'),exploratory=True)
    (a.dest/'locked.json').write_text(json.dumps(lock,indent=2))
    print(time.strftime('%T'),'closed',sha(a.dest/'locked.json'),checks,report['equal_room_mean'],flush=True)
def predict_all(a):
    lock=json.loads((a.dest/'locked.json').read_bytes())
    assert lock['source']==source() and lock['estimator']==sha(a.dest/'energy.joblib')
    assert lock['audit']==sha(a.dest/'room_validation.json')
    assert lock['mix']==(.5 if all(gate(json.loads((a.dest/'room_validation.json').read_bytes())).values()) else 0.)
    prior=json.loads((a.head/'predicted.json').read_bytes())
    proof=dict(energy=sha(a.dest/'locked.json'),semantic=sha(a.head/'predicted.json'),files={})
    model=joblib.load(a.dest/'energy.joblib')
    masks=[]
    for name in METHODS:
        p=a.work/(name+'.npz')
        assert sha(p)==prior['variants'][name]['sha256']
        masks.append(sparse(p)[0])
    raw=np.load(a.features/'feats_dev_test.npy',mmap_mode='r')
    assert raw.shape==(13786,7,251,64)
    m,valid=predict(model,raw,masks[0]|masks[1])
    for name in METHODS:
        file=a.work/(name+'.npz')
        active,az,metres=sparse(file)
        use=active&valid
        mixture=lock['mix']
        metres[use]=(1-mixture)*metres[use]+mixture*m[use]
        ids=np.flatnonzero(active).astype(np.int32)
        variant='Energy'+name
        dst=a.work/(variant+'.npz')
        np.savez(dst,indices=ids,azimuth=az.flat[ids],meters=metres.flat[ids])
        proof['files'][variant]=dict(sha256=sha(dst),n_active=len(ids),changed=int(use.sum()))
    print('inference',proof,flush=True)
    (a.dest/'predicted.json').write_text(json.dumps(proof,indent=2))
def evaluate(a):
    proof=json.loads((a.dest/'predicted.json').read_bytes())
    assert proof['energy']==sha(a.dest/'locked.json') and proof['semantic']==sha(a.head/'predicted.json')
    for k,v in proof['files'].items():assert sha(a.work/(k+'.npz'))==v['sha256']
    assert sha(a.features/'split_manifest.json')==MANIFEST
    clips=json.loads((a.features/'split_manifest.json').read_bytes())['splits']['dev_test']
    assert len(clips)==13786 and all(c['fold']==4 for c in clips)
    truth=load_truth(clips,a.data_root)
    assert len(truth.cells)==935869
    w=np.vstack([np.ones(78),np.random.default_rng(202503).multinomial(78,np.ones(78)/78,size=2000)])
    rows=[];pairs=[];points={}
    for name in ['Author','AcousticMoment','Joint','EnergyAcousticMoment','EnergyJoint']:
        for policy in POLICIES:
            f=name+'_'+policy+'.npz'
            if name.startswith('Energy'):
                keys,st=score_arrays(truth,*sparse(a.work/(name+'.npz')),policy)
                np.savez_compressed(a.dest/f,keys=keys,stats=st)
            else:
                with np.load((a.head if name=='Joint' else a.upstream)/f) as z:keys,st=z['keys'],z['stats']
            np.testing.assert_array_equal(keys,truth.keys)
            pt=scores((w@st.reshape(78,-1)).reshape(-1,8,13))
            points[name,policy]=pt
            rows.append(dict(variant=name,policy=policy,**{k:float(v[0]) for k,v in pt.items()}))
            print(json.dumps(rows[-1]),flush=True)
            if name.startswith('Energy'):
                for ref in dict.fromkeys(['Author','AcousticMoment',name[6:]]):
                    for k in METRICS:
                        diff=pt[k]-points[ref,policy][k]
                        lo,hi=np.percentile(diff[1:],[2.5,97.5])
                        pairs.append(dict(variant=name,vs=ref,policy=policy,metric=k,diff=diff[0],lower=lo,upper=hi,draws=2000,seed=202503))
    write(a.dest/'summary.csv',rows)
    write(a.dest/'paired.csv',pairs)
    (a.dest/'complete').write_text(proof['energy'])
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('dest','features','head','work','upstream','data-root'):
        p.add_argument('--'+k,type=Path,required=k in ('dest','features'))
    p.add_argument('--stage',choices=['fit','predict','test'],required=True)
    a=p.parse_args()
    assert (a.stage=='test')==(a.data_root is not None)
    {'fit':train,'predict':predict_all,'test':evaluate}[a.stage](a)
