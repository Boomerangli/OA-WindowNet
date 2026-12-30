"""Extract the frozen ONE-PEACE embeddings. No labels are opened in this stage."""
import argparse,time,os,json,hashlib
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from opaudio import load_audio_model
from wav_archive import StereoAudio

def plans(manifest):
    # Four types of room in calibration: all two former inner validation rooms
    # plus a fixed, label-independent 1/8 systematic sample of training recordings.
    groups=manifest["splits"]
    return {"cal":groups["inner_val"]+groups["inner_train"][::8],"test":groups["dev_test"]}

def mmap(path,shape,dtype):
    f=np.lib.format.open_memmap(path,mode='r+' if path.exists() else 'w+',dtype=dtype,shape=shape)
    if f.shape!=shape or f.dtype!=np.dtype(dtype):raise ValueError(path)
    return f

@torch.inference_mode()
def run(args):
    raw=args.manifest.read_bytes()
    sha=hashlib.sha256(raw).hexdigest()
    assert sha=='bcaac1f948d8d38b7ac22100f8da18b57c4f380acfdc3828c0f59f114334f3bf'
    sets=plans(json.loads(raw))
    args.out.mkdir(exist_ok=True,parents=True)
    audio=StereoAudio(args.audio_root,args.partial)
    start=time.time()
    arrays={}
    for part,clips in sets.items():
        arrays[part]=(mmap(args.out/(part+'.npy'),(len(clips),50,1536),'float16'),
                      mmap(args.out/(part+'_done.npy'),(len(clips),),'uint8'))
    print('Audio available',len(audio.entries),'target counts',[len(v) for v in sets.values()],flush=True)
    if all(done.all() for _,done in arrays.values()):
        (args.out/'complete').write_text(sha)
        return
    # On the first run, compare to the unaccelerated FP32 path on a fixed sample.
    first=next(c['wav'] for clips in sets.values() for c in clips if audio.has(c['wav']))
    example=audio.load(first).mean(0).reshape(50,2400)
    frames=torch.from_numpy(example[:16]).cuda()
    check=args.out/'precision.json'
    if not check.exists():
        fp=load_audio_model(args.weights,'cuda',torch.float32,periodic=False)
        reference=fp(frames)
        del fp
        torch.cuda.empty_cache()
    net=load_audio_model(args.weights,'cuda',torch.bfloat16,periodic=True)
    if not check.exists():
        probe=net(frames)
        similarity=F.cosine_similarity(probe,reference)
        meta=dict(min_cosine=float(similarity.min()),mean_cosine=float(similarity.mean()),n=16,
                  mean_abs_error=float((reference-probe).abs().mean()),manifest=sha,
                  numerical_check_record=first)
        print('Precision comparison',meta,flush=True)
        if not (meta['mean_cosine']>0.985 and meta['min_cosine']>0.93):
            raise ValueError('Require fallback to FP32')
        check.write_text(json.dumps(meta,indent=2))
    seen=0
    for part,clips in sets.items():
        outputs,done=arrays[part]
        while True:
            audio.refresh()
            selected=[i for i,c in enumerate(clips) if not done[i] and audio.has(c['wav'])]
            print(part,'available',len(selected),'already',int(done.sum()),flush=True)
            if not selected:break
            for pos in range(0,len(selected),args.batch):
                ix=selected[pos:pos+args.batch]
                waves=np.stack([audio.load(clips[i]['wav']).mean(0) for i in ix])
                batch=torch.from_numpy(waves.reshape(-1,2400)).cuda()
                emb=net(batch).view(len(ix),50,1536).cpu().numpy()
                if not np.isfinite(emb).all():raise FloatingPointError('Bad embedding')
                outputs[ix]=emb
                done[ix]=1
                seen+=len(ix)
                if pos%(args.batch*50)==0 or pos+len(ix)==len(selected):
                    outputs.flush()
                    done.flush()
                    print(part,int(done.sum()),len(clips),round(seen/(time.time()-start),2),'clips/s', 'peak GiB',round(torch.cuda.max_memory_allocated()/2**30,3),flush=True)
            if not args.partial:break
        outputs.flush()
        done.flush()
    if all(done.all() for _,done in arrays.values()):
        (args.out/'complete').write_text(sha)
        print('Semantic cache ready',flush=True)
    elif not args.partial:raise RuntimeError('Incomplete WAV inventory')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--audio-root',type=Path,required=True)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--batch',type=int,default=4)
    p.add_argument('--partial',action='store_true')
    run(p.parse_args())
