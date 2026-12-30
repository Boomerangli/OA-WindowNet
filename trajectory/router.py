"""Select ReCoOP distance heads from the held-room training statistics only."""
from pathlib import Path
import json,sys,os,argparse
import numpy as np
from motion import track
from score_semantic import sha,write,sparse,METRICS,POLICIES
from recmetrics import load_truth,score_arrays
from stereo_seld.paired_compare import scores
from learn_transfer import MANIFEST
BASE=('Author','Direction','Track')
NEW=('Routed','DualRange')
def freeze(root):
    # Without the predicted class count, the held-room record is only an oracle diagnostic.
    table=root/'validation/range_validation.json'
    cfg=json.loads(table.read_bytes())
    val=json.loads((root/'validation/locked.json').read_bytes())
    assert val['validation']['range']==sha(table) and val['manifest']==MANIFEST
    assert cfg['n_clips']==16214 and cfg['n_rooms']==9 and cfg['selected_name']=='teacher_80'
    routes={}
    for mode in ('isolated','overlap'):
        d=cfg['pooled_common'][mode]
        routes[mode]=min(('subset_energy',cfg['selected_name']),key=lambda name:d[name]['macro_rde'])
    names=['semantic/predicted.json','energy/predicted.json','validation/predicted.json','motion/predicted.json',
           'energy/locked.json','validation/locked.json','motion/locked.json','validation/range_validation.json']
    lock=dict(primary='Routed',folds=[3],n_train=16214,manifest=MANIFEST,routes=routes,variants=NEW,
              files={k:sha(root/k) for k in names},source=sha(Path(__file__)),exploratory=True)
    folder=root/'router';folder.mkdir(exist_ok=True)
    with (folder/'locked.json').open('x') as f:json.dump(lock,f,indent=2)
    print(routes,sha(folder/'locked.json'),flush=True)
def estimators(on,prior,small,full,routes,w1,w2):
    # Reverse the two known, fixed convex combinations only on supported classes.
    # Both heads have positive support in all classes in this experiment.
    s=(small.astype(float)-(1-w1)*prior.astype(float))/w1
    b=(full.astype(float)-(1-w2)*prior.astype(float))/w2
    if (s[on]<=0).any() or (b[on]<=0).any():raise ValueError('nonpositive teacher estimate')
    opt={'subset_energy':s,'teacher_80':b}
    routed=np.where(on.sum(2,keepdims=True)==1,opt[routes['isolated']],opt[routes['overlap']])
    # The first rule retains the original 1/4 estimate. Control: equal inverse-range pooling.
    r=(1-w2)*prior+w2*routed
    h=np.zeros_like(r)
    h[on]=3/(1/np.maximum(.01,prior[on])+1/s[on]+1/b[on])
    return r.astype(np.float32),h.astype(np.float32)
def apply(root,work,cache):
    dst=root/'router'
    lock=json.loads((dst/'locked.json').read_bytes())
    assert lock['source']==sha(Path(__file__))
    for k,v in lock['files'].items():assert sha(root/k)==v
    def read(key):return json.loads((root/(key+'.json')).read_bytes())
    main=read('semantic/predicted')
    assert sha(cache/'out/test_views.npy')==main['geometry']['cache']
    view=np.load(cache/'out/test_views.npy',mmap_mode='r')
    assert all(read('energy/room_validation')['support']) and all(read('validation/range_validation')['support'])
    h={'AcousticMoment':main['variants']['AcousticMoment']['sha256'],
       'EnergyAcousticMoment':read('energy/predicted')['files']['EnergyAcousticMoment']['sha256'],
       'Direction':read('validation/predicted')['outputs']['Direction']['digest'],
       'Track':read('motion/predicted')['files']['Track']}
    rows={}
    for k,digest in h.items():
        place=work/(k+'.npz')
        assert sha(place)==digest
        rows[k]=sparse(place)
    on,az,full=rows['Direction']
    for active,_,_ in rows.values():np.testing.assert_array_equal(on,active)
    final_angle=rows['Track'][1]
    width=np.array([r['width_frames'] for r in read('motion/locked')['motion']])
    estimates=estimators(on,rows['AcousticMoment'][2],rows['EnergyAcousticMoment'][2],full,lock['routes'],
                 read('energy/locked')['mix'],read('validation/locked')['range_weight'])
    outputs={}
    for name,r in zip(NEW,estimates):
        dist,angle,_=track(on,az,r,view,width)
        np.testing.assert_array_equal(angle,final_angle)
        idx=np.flatnonzero(on).astype(np.int32)
        f=work/(name+'.npz')
        np.savez(f,indices=idx,azimuth=final_angle.flat[idx],meters=dist.flat[idx])
        outputs[name]=sha(f)
    with (dst/'predicted.json').open('x') as f:json.dump(dict(locked=sha(dst/'locked.json'),files=outputs),f,indent=2)
    print('Anonymous estimates fixed',flush=True)
def evaluate(root,work,manifest,data_root):
    dst=root/'router'
    proof=json.loads((dst/'predicted.json').read_bytes())
    assert proof['locked']==sha(dst/'locked.json') and sha(manifest)==MANIFEST
    for k in NEW:assert sha(work/(k+'.npz'))==proof['files'][k]
    clips=json.loads(manifest.read_bytes())['splits']['dev_test']
    assert len(clips)==13786 and all(c['fold']==4 for c in clips)
    truth=load_truth(clips,data_root)
    assert len(truth.cells)==935869 and len(truth.keys)==78
    w=np.vstack([np.ones(78),np.random.default_rng(202503).multinomial(78,np.ones(78)/78,size=2000)])
    rows=[];pairs=[];points={}
    for name in BASE+NEW:
        for policy in POLICIES:
            f=name+'_'+policy+'.npz'
            if name in NEW:
                keys,st=score_arrays(truth,*sparse(work/(name+'.npz')),policy)
                np.savez_compressed(dst/f,keys=keys,stats=st)
            else:
                place={'Author':root,'Direction':root/'validation','Track':root/'motion'}[name]
                with np.load(place/f) as z:keys,st=z['keys'],z['stats']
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
    write(dst/'summary.csv',rows);write(dst/'paired.csv',pairs)
    (dst/'complete').write_text(proof['locked'])
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('root','work','cache','manifest','data-root'):
        p.add_argument('--'+key,type=Path,required=key=='root')
    p.add_argument('--stage',choices=['fit','predict','test'],required=True)
    a=p.parse_args()
    assert (a.stage=='test')==(a.data_root is not None)
    if a.stage=='fit':freeze(a.root)
    elif a.stage=='predict':apply(a.root,a.work,a.cache)
    else:evaluate(a.root,a.work,a.manifest,a.data_root)
