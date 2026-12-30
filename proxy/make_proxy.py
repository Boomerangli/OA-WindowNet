"""Extract ReCoOP predictions on controlled, label-free superpositions and level views.

The source of metadata is the original task split manifest. Only the calibration fold
undergoes mixing. Nothing in this file opens any label files. At inference, test
audio retains the original timing, and existing unmodified predictions are reused.
"""
import argparse,hashlib,json,os,time,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from threadpoolctl import threadpool_limits
import numpy as np
import torch
from augment import make_plan,mix
from opaudio import load_audio_model
from recfeatures import extract_spatial
from wav_archive import StereoAudio
from checkpoints import load_pair
from make_semantic import plans,mmap

MANIFEST="bcaac1f948d8d38b7ac22100f8da18b57c4f380acfdc3828c0f59f114334f3bf"
GAINS=(0.,-3.,3.)
SEED=202603

def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def msg(*words):
    print(time.strftime('%F %T'),*words,flush=True)

def safe_file(path,d):
    data=json.dumps(d,indent=2,sort_keys=True,allow_nan=False)
    if path.exists():
        if path.read_text()!=data:raise ValueError('different parameters: '+str(path))
        return
    tmp=path.with_suffix('.writing')
    tmp.write_text(data);tmp.replace(path)

def calibrated_data(a):
    if sha(a.manifest)!=MANIFEST:raise ValueError('incorrect split')
    groups=plans(json.loads(a.manifest.read_bytes()))
    if not all(c['fold']==3 for c in groups['cal']) or len(groups['cal'])!=5051:raise ValueError('wrong training fold')
    if not all(c['fold']==4 for c in groups['test']) or len(groups['test'])!=13786:raise ValueError('wrong test fold')
    return groups

def active_plan(a):
    groups=calibrated_data(a)
    plan=make_plan(groups['cal'],seed=SEED)
    if len(plan)!=5051:raise ValueError('training plan')
    safe_file(a.out/'mixtures.json',plan)
    identity=dict(manifest=MANIFEST,frames=50,levels_db=GAINS,pairing=sha(a.out/'mixtures.json'),
                  augmentation=sha(Path(__file__).with_name('augment.py')),code=sha(__file__),seed=SEED,torch=str(torch.__version__))
    safe_file(a.out/'frontend.json',identity)
    return groups,plan

def frontend(w):
    return np.stack([extract_spatial(w),extract_spatial(w[::-1].copy())])

@torch.inference_mode()
def estimate(nets,spatial,embeddings,gains):
    """A uniform digital gain adds its dB value only to the first two spectral channels.
    An invariant semantic representation is explicitly shared among level variants.
    """
    b=len(spatial)
    spatial=torch.from_numpy(spatial).cuda()
    sem=torch.from_numpy(np.ascontiguousarray(embeddings,dtype=np.float32)).cuda().repeat_interleave(2,dim=0)
    result=[]
    for gain in gains:
        x=spatial.clone()
        if gain:
            x[:,:,:2].add_(gain).clamp_(min=-100.)
        x=x.flatten(0,1)
        doa,sde=nets[0](x,sem),nets[1](x)
        y=torch.stack([doa[...,:13],sde[...,:13],doa[...,13:26],doa[...,26:39],sde[...,39:52]],dim=-1)
        y=y.reshape(b,2,50,13,5)
        y[:,1,:,:,3].neg_()
        result.append(y)
    val=torch.stack(result,dim=1).cpu().numpy()
    if not np.isfinite(val).all():raise ValueError('nonfinite prediction')
    return val

def stage(a):
    torch.set_num_threads(1)
    a.out.mkdir(parents=True,exist_ok=True)
    a.work.mkdir(parents=True,exist_ok=True)
    groups,plan=active_plan(a)
    cal=a.stage=='mix'
    clips=groups['cal' if cal else 'test']
    n=len(clips);gains=GAINS if cal else GAINS[1:]
    storage=a.work/(a.stage+'_views.npy')
    out=mmap(storage,(n,len(gains),2,50,13,5),'float32')
    flags=mmap(a.work/(a.stage+'_done.npy'),(n,),'uint8')
    if cal:
        if flags.any() and not (a.work/'mix_sem.npy').exists():raise ValueError('Missing semantic state')
        mix_sem=mmap(a.work/'mix_sem.npy',(n,50,1536),'float16')
    audio=StereoAudio(a.audio_root,partial=True)
    required={c['wav'] for c in clips}
    assert required.issubset(audio.entries) or all(audio.has(k) for k in required)
    if cal:
        net=load_audio_model(a.encoder,'cuda',torch.bfloat16,periodic=True).eval()
    else:
        proof=json.loads(a.proof.read_bytes())
        assert sha(a.cache/'emb/test.npy')==proof['bytes_verified']['emb/test.npy']
        assert sha(a.cache/'out/test_views.npy')==proof['bytes_verified']['out/test_views.npy']
        sem=np.load(a.cache/'emb/test.npy',mmap_mode='r')
        assert np.load(a.cache/'emb/test_done.npy').all() and np.load(a.cache/'out/test_done.npy').all()
        original=np.load(a.cache/'out/test_views.npy',mmap_mode='r')
    nets=load_pair(a.weights,'cuda')
    def fetch(i):
        if not cal:return audio.load(clips[i]['wav'])
        r=plan[i]
        return mix(audio.load(clips[r['a']]['wav']),audio.load(clips[r['b']]['wav']),r)
    start=time.monotonic()
    required=np.flatnonzero(flags==0)
    msg(a.stage,'total',n,'remaining',len(required),'batch',a.batch)
    check=[]
    with threadpool_limits(limits=1,user_api='blas'),ThreadPoolExecutor(max_workers=a.workers) as pool,torch.inference_mode():
        for j in range(0,len(required),a.batch):
            rows=required[j:j+a.batch]
            waves=list(pool.map(fetch,rows))
            fut=[pool.submit(frontend,w) for w in waves]
            if cal:
                frames=np.stack(waves).mean(axis=1).reshape(-1,2400)
                emb=net(torch.from_numpy(frames).cuda()).view(len(rows),50,1536).cpu().numpy().astype(np.float16)
            else:emb=sem[rows]
            spatial=np.stack([f.result() for f in fut])
            if not cal and j==0:
                reference=estimate(nets,spatial,emb,[0.])[:,0]
                diff=np.abs(reference-original[rows])
                msg('baseline replay',float(diff.max()),float(diff.mean()))
                if diff.max()>0.005 or diff.mean()>1e-4:raise ValueError('Unexpected baseline replay error')
            out[rows]=estimate(nets,spatial,emb,gains)
            if cal:mix_sem[rows]=emb
            flags[rows]=1
            total=j+len(rows)
            if j==0 or total//200>(total-len(rows))//200 or total==len(required):
                out.flush()
                if cal:mix_sem.flush()
                flags.flush()
                msg(a.stage,int(flags.sum()),n,'rate',round(total/(time.monotonic()-start),3),'peak_GB',round(torch.cuda.max_memory_allocated()/1e9,3))
    assert (flags==1).all()
    result=dict(rows=n,stage=a.stage,gains=gains,sha256=sha(storage),source=sha(a.out/'frontend.json'))
    if cal:result['semantic_sha256']=sha(a.work/'mix_sem.npy')
    safe_file(a.out/(a.stage+'_complete.json'),result)
    msg('Verified',result)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ('work','out','weights','audio-root','manifest','encoder','proof','cache'):
        p.add_argument('--'+flag,type=Path,required=True)
    p.add_argument('--stage',choices=('mix','test'),required=True)
    p.add_argument('--batch',type=int,default=8)
    p.add_argument('--workers',type=int,default=5)
    stage(p.parse_args())
