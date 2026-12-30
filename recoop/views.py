"""ReCoOP baseline and left/right test views. Does not open any labels."""
import argparse
import time
import json
import hashlib
import concurrent.futures as cf
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from wav_archive import StereoAudio
from make_semantic import plans,mmap
from recfeatures import extract_spatial
from checkpoints import load_pair

def extract(clip,archive):
    x=archive.load(clip['wav'])
    return np.stack((extract_spatial(x),extract_spatial(np.ascontiguousarray(x[::-1]))))

def verify_input(a,done,sem,clips):
    if done.shape!=(len(clips),) or sem.shape!=(len(clips),50,1536):
        raise ValueError('Wrong semantic cache dimensionality')
    if not a.partial and not done.all():raise ValueError('Semantic vectors are incomplete')

@torch.inference_mode()
def infer(a):
    torch.set_num_threads(1)
    raw=a.manifest.read_bytes()
    sha=hashlib.sha256(raw).hexdigest()
    assert sha=='bcaac1f948d8d38b7ac22100f8da18b57c4f380acfdc3828c0f59f114334f3bf'
    if not a.partial and sha!=(a.semantic/'complete').read_text().strip():
        raise ValueError('Unverified embedding cache')
    sets=plans(json.loads(raw))
    source=StereoAudio(a.audio_root,a.partial)
    a.out.mkdir(exist_ok=True,parents=True)
    net1,net2=load_pair(a.weights,'cuda')
    print('Both official checkpoints loaded. Strict state dict validation passed.',flush=True)
    print('Matched semantic embeddings:', (a.semantic/'precision.json').read_text(),flush=True)
    start=time.monotonic()
    seen=0
    complete=True
    with threadpool_limits(limits=1,user_api='blas'),cf.ThreadPoolExecutor(a.workers) as pool:
        for stage,clips in sets.items():
            done=np.load(a.semantic/(stage+'_done.npy'),mmap_mode='r')
            sem=np.load(a.semantic/(stage+'.npy'),mmap_mode='r')
            verify_input(a,done,sem,clips)
            out=mmap(a.out/(stage+'_views.npy'),(len(clips),2,50,13,5),'float32')
            have=mmap(a.out/(stage+'_done.npy'),(len(clips),),'uint8')
            take=[i for i,c in enumerate(clips) if done[i] and not have[i] and source.has(c['wav'])]
            print('Views',stage,len(take), 'of',len(clips),flush=True)
            for base in range(0,len(take),a.batch):
                ix=take[base:base+a.batch]
                X=np.stack(list(pool.map(lambda i:extract(clips[i],source),ix)))
                inputs=torch.from_numpy(X).cuda().flatten(0,1)
                # The sum channel is invariant under swapping; embeddings are shared.
                emb=torch.from_numpy(sem[ix]).float().cuda().repeat_interleave(2,dim=0)
                direct=net1(inputs,emb)
                dist=net2(inputs)
                pred=torch.stack([direct[:,:,:13],dist[:,:,:13],direct[:,:,13:26],direct[:,:,26:39],dist[:,:,39:52]],dim=-1)
                values=pred.cpu().numpy().reshape(len(ix),2,50,13,5)
                values[:,1,:,:,3]*=-1
                if not np.isfinite(values).all():raise FloatingPointError('Non-finite prediction')
                out[ix]=values
                have[ix]=1
                seen+=len(ix)
                if base%(a.batch*40)==0 or base+len(ix)==len(take):
                    out.flush();have.flush()
                    print(stage,int(have.sum()),'/',len(have),round(seen/(time.monotonic()-start),2),'clips/s',flush=True)
            complete=complete and bool(have.all())
    if complete:(a.out/'views-complete').write_text(sha)
    print('Complete:',complete,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('manifest','weights','semantic','audio-root','out'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--partial',action='store_true')
    p.add_argument('--workers',type=int,default=5)
    p.add_argument('--batch',type=int,default=16)
    infer(p.parse_args())
