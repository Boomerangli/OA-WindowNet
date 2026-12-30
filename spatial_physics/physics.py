"""Additional room-validated spatial refinements of ReCoOP. Stages keep predictions separate from labels."""
from pathlib import Path
import numpy as np
import argparse,json,joblib,hashlib,time
from threadpoolctl import threadpool_limits
from score_semantic import sha,sparse,write,METRICS,POLICIES
from learn_transfer import MANIFEST
import range_teacher,spatial_cv
from spatial_features import features
from recmetrics import load_truth,score_arrays
from stereo_seld.paired_compare import scores
from calibrate import angle

BASE=('Author','AcousticMoment','EnergyAcousticMoment')
NEW=('RangeOnly','Direction','Coherent')

def code():
    base=Path(__file__).resolve().parent
    result={k:sha(base/k) for k in ('learn_transfer.py','range_teacher.py','spatial_cv.py','spatial_features.py','physics.py')}
    result['energy_adapt.py']=sha(base.parent/'energy_adapt'/'energy_adapt.py')
    return result

def check(dir_,kind):
    f=dir_/(kind+'_validation.json')
    d=json.loads(f.read_bytes())
    assert d['checkpoint_sha256']==sha(dir_/(kind+'.joblib'))
    return d
def lock(a):
    r=check(a.dest,'range')
    t=check(a.dest,'direction')
    assert len(t['rooms'])==r['n_rooms']==9 and r['n_clips']==16214
    group=r['equal_room_common']
    best=group[r['selected_name']]
    ref=group['subset_energy']
    # Adopt 3:1 when both validation errors improve, equal weighting otherwise.
    w=.75 if all(best[k]<=ref[k] for k in ('macro_rde','macro_mae_m')) else .50
    eligible=t['regressor']['mae']<t['anchor']['mae'] and t['regressor']['within20']>t['anchor']['within20']
    spec=dict(protocol='physics-v1',exploratory=True,n_train=16214,folds=[3],manifest=MANIFEST,
         primary='Coherent',variants=NEW,range_weight=w,angle_strength=1/3 if eligible else 0.,
         sources=code(),validation={k:sha(a.dest/(k+'_validation.json')) for k in ('range','direction')},
         reference=sha(a.parent/'predicted.json'),energy=sha(a.energy/'predicted.json'))
    with (a.dest/'locked.json').open('x') as f:json.dump(spec,f,indent=2)
    print('LOCK',sha(a.dest/'locked.json'),w,spec['angle_strength'],flush=True)
def refine(p,active,az,physical,strength):
    # The acoustic regressor was trained on isolated frames: no angular fusion across source classes.
    # Enforce local agreement to protect simultaneous or moving emitters.
    diff=physical[:,:,None]-az
    trust=np.exp(-.5*(diff/20.)**2)*(active.sum(axis=2,keepdims=True)==1)
    a=(az+strength*trust*diff).astype(np.float32)
    num=a.copy();den=np.ones_like(a)
    for offset in range(1,5):
        for curr,other in [(slice(offset,None),slice(None,-offset)),(slice(None,-offset),slice(offset,None))]:
            step=a[:,other]-a[:,curr]
            w=active[:,other]*np.square(p[:,other])*np.exp(-.5*((offset/2.)**2+(step/10.)**2))
            num[:,curr]+=w*a[:,other]
            den[:,curr]+=w
    return (num/den).astype(np.float32)
def reliable(x,p,on):
    # ReCoOP activity combined with mirror, branch and local continuity checks.
    # This filter only removes weak events, never adds additional activations.
    left=x[:,0,...,:2].mean(-1);right=x[:,1,...,:2].mean(-1)
    pa=x[:,:,:, :,0].mean(1);pd=x[:,:,:, :,1].mean(1)
    d=np.abs(angle(x[:,0])-angle(x[:,1]))
    nbr=np.maximum(np.pad(p[:,:-1],((0,0),(1,0),(0,0))),
                   np.pad(p[:,1:],((0,0),(0,1),(0,0))))
    penalty=(np.abs(pa-pd)+np.abs(left-right)+np.clip((d-10.)/20.,0,1)+np.clip(p-nbr,0,1))/4
    return on & (p-.35*penalty>.5)
def apply(a):
    cfg=json.loads((a.dest/'locked.json').read_bytes())
    assert code()==cfg['sources']
    for kind in cfg['validation']:
        assert sha(a.dest/(kind+'_validation.json'))==cfg['validation'][kind]
        check(a.dest,kind)
    assert sha(a.parent/'predicted.json')==cfg['reference'] and sha(a.energy/'predicted.json')==cfg['energy']
    ref=json.loads((a.parent/'predicted.json').read_bytes())
    m=a.work/'AcousticMoment.npz'
    assert sha(m)==ref['variants']['AcousticMoment']['sha256']
    assert sha(a.cache/'out/test_views.npy')==ref['geometry']['cache']
    on,az,previous=sparse(m)
    angle_model=joblib.load(a.dest/'direction.joblib')
    range_model=joblib.load(a.dest/'range.joblib')
    raw=np.load(a.features/'feats_dev_test.npy',mmap_mode='r')
    x=np.load(a.cache/'out/test_views.npy',mmap_mode='r')
    assert len(raw)==len(x)==len(on)==13786
    horizontal=np.zeros(on.shape[:2],np.float32)
    for j in range(0,len(raw),32):
        s=slice(j,j+32)
        horizontal[s]=spatial_cv.infer(angle_model,features(raw[s]))
        if j%3200==0:print(time.strftime('%T'),'angular',j,flush=True)
    d,valid=range_teacher.predict(range_model,raw,on)
    weight=cfg['range_weight']
    v=previous.copy()
    v[valid]=(1-weight)*previous[valid]+weight*d[valid]
    p=x[...,:2].mean((1,4))
    improved=refine(p,on,az,horizontal,cfg['angle_strength'])
    selected=reliable(x,p,on)
    report={'locked':sha(a.dest/'locked.json'),'outputs':{}}
    for name,active,direction in zip(NEW,(on,on,selected),(az,improved,improved)):
        mask=np.flatnonzero(active).astype(np.int32)
        target=a.work/(name+'.npz')
        assert np.isfinite(direction).all() and np.isfinite(v).all() and (v>=0).all()
        np.savez(target,indices=mask,azimuth=direction.flat[mask],meters=v.flat[mask])
        report['outputs'][name]=dict(count=len(mask),digest=sha(target))
    with (a.dest/'predicted.json').open('x') as f:json.dump(report,f,indent=2)
    print('Predictions confirmed',report,flush=True)

def test(a):
    proof=json.loads((a.dest/'predicted.json').read_bytes())
    assert proof['locked']==sha(a.dest/'locked.json') and set(proof['outputs'])==set(NEW)
    for name in NEW:assert sha(a.work/(name+'.npz'))==proof['outputs'][name]['digest']
    manifest=a.features/'split_manifest.json'
    assert sha(manifest)==MANIFEST
    clips=json.loads(manifest.read_bytes())['splits']['dev_test']
    assert len(clips)==13786 and all(c['fold']==4 for c in clips)
    truth=load_truth(clips,a.data_root)
    assert len(truth.keys)==78 and len(truth.cells)==935869
    w=np.vstack([np.ones(78),np.random.default_rng(202503).multinomial(78,np.ones(78)/78,size=2000)])
    rows=[];pairs=[];points={}
    for name in BASE+NEW:
        for policy in POLICIES:
            key=name+'_'+policy+'.npz'
            if name in NEW:
                keys,st=score_arrays(truth,*sparse(a.work/(name+'.npz')),policy)
                np.savez_compressed(a.dest/key,keys=keys,stats=st)
            else:
                with np.load((a.energy if name=='EnergyAcousticMoment' else a.upstream)/key) as z:keys,st=z['keys'],z['stats']
            np.testing.assert_array_equal(keys,truth.keys)
            pt=scores((w@st.reshape(78,-1)).reshape(-1,8,13))
            points[name,policy]=pt
            rows.append(dict(variant=name,policy=policy,**{k:float(v[0]) for k,v in pt.items()}))
            print(json.dumps(rows[-1]),flush=True)
            if name in NEW:
                for ref in BASE:
                    for k in METRICS:
                        diff=pt[k]-points[ref,policy][k]
                        lo,hi=np.percentile(diff[1:],[2.5,97.5])
                        pairs.append(dict(variant=name,vs=ref,policy=policy,metric=k,diff=diff[0],lower=lo,upper=hi,draws=2000,seed=202503))
    write(a.dest/'summary.csv',rows);write(a.dest/'paired.csv',pairs)
    (a.dest/'complete').write_text(proof['locked'])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for arg in ['features','parent','energy','cache','dest','upstream','work','data-root']:
        p.add_argument('--'+arg,type=Path,required=arg in ('dest','parent','energy'))
    p.add_argument('--stage',choices=['lock','predict','test'],required=True)
    a=p.parse_args()
    assert (a.stage=='test')==(a.data_root is not None)
    with threadpool_limits(limits=3):{'lock':lock,'predict':apply,'test':test}[a.stage](a)
