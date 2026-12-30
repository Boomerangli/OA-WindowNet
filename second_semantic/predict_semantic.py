"""Apply a frozen ReCoOP activity head. Only numeric arrays are read at inference."""
from pathlib import Path
import argparse,json,os,time
import numpy as np
import torch
from fit_semantic import sha
from rules import decisions
from semantic_head import predict
from build_geometry import acoustic_distance

def run(a):
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    lock=json.loads((a.model/'locked.json').read_bytes())
    for file,digest in lock['model_files'].items():
        if sha(Path(__file__).with_name(file))!=digest:raise ValueError(file)
    assert sha(a.model/'head.pt')==lock['head']
    for name in ['out/test_views.npy','emb/test.npy']:
        assert sha(a.cache/name)==lock['expected_inputs'][name]
    geo=json.loads((a.work/'geometry.json').read_bytes())
    assert geo['geometry']==sha(a.work/'geometry.npz') and geo['cache']==lock['expected_inputs']['out/test_views.npy']
    with np.load(a.work/'geometry.npz',allow_pickle=False) as z:
        active,angle,dist,extra,guard=(z[key] for key in ['base','angle','meter','estimate','trust'])
    x=np.load(a.cache/'emb/test.npy',mmap_mode='r')
    v=np.load(a.cache/'out/test_views.npy',mmap_mode='r')
    assert len(v)==len(active)==len(x)==13786 and active.shape==(13786,50,13)
    probabilities=predict(torch.load(a.model/'head.pt',map_location='cpu',weights_only=True),x,device='cpu')
    np.save(a.work/'event_prob.npy',probabilities)
    print('Semantic probability rows',len(probabilities),time.strftime('%T'),flush=True)
    variants={'AcousticMoment':(active,angle)}
    variants.update(decisions(v,probabilities,angle,lock['params']))
    proof={'lock':sha(a.model/'locked.json'),'source':sha(Path(__file__)),'geometry':geo,
           'feature_extractor':sha(Path(__file__).with_name('build_geometry.py')),
           'probabilities':sha(a.work/'event_prob.npy'),'variants':{}}
    for name,(on,az) in variants.items():
        m=acoustic_distance(on,dist,extra,guard)
        mask=np.flatnonzero(on).astype(np.int32)
        p=a.work/(name+'.npz')
        np.savez(p,indices=mask,azimuth=az.flat[mask],meters=m.flat[mask])
        proof['variants'][name]={'sha256':sha(p),'n_active':int(on.sum())}
        print(name,int(on.sum()),flush=True)
    with (a.model/'predicted.json').open('x') as handle:json.dump(proof,handle,indent=2)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ('model','cache','work'):p.add_argument('--'+flag,type=Path,required=True)
    run(p.parse_args())
