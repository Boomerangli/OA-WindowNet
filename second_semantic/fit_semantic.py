"""Fit a ReCoOP supplementary activity head with held-out rooms. Only fold3 labels."""
from pathlib import Path
import json,sys,hashlib,argparse,os,time
from sklearn.model_selection import GroupKFold
import torch,numpy as np
from recmetrics import load_truth
from semantic_head import fit,predict
from rules import rule_params
MANIFEST='bcaac1f948d8d38b7ac22100f8da18b57c4f380acfdc3828c0f59f114334f3bf'
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def run(a):
    start=time.time()
    def msg(*words):print(time.strftime('%T'),*words,round(time.time()-start,1),'s',flush=True)
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    assert sha(a.manifest)==MANIFEST
    root=Path(__file__).resolve().parent
    identity=dict(manifest=MANIFEST,n_cal=5051,primary='Joint',folds=[3],
        variants=['Prior','Semantic','Joint'],exploratory=True,
        seed=202503,epochs=20,room_splits=3,model_files={k:sha(root/k) for k in ['semantic_head.py','rules.py','fit_semantic.py']},
        expected_inputs=json.loads(a.cache_proof.read_bytes())['bytes_verified'])
    a.dest.mkdir(parents=True,exist_ok=True)
    stamp=a.dest/'spec.json'
    if stamp.exists():assert json.loads(stamp.read_bytes())==identity
    else:stamp.write_text(json.dumps(identity,indent=2))
    assert not (a.dest/'locked.json').exists()
    sets=json.loads(a.manifest.read_bytes())['splits']
    train=sets['inner_val']+sets['inner_train'][::8]
    del sets
    assert len(train)==5051 and all(c['fold']==3 for c in train)
    assert sha(a.cache/'emb/cal.npy')==identity['expected_inputs']['emb/cal.npy']
    x=np.load(a.cache/'emb/cal.npy',mmap_mode='r')
    assert np.load(a.cache/'emb/cal_done.npy').all() and x.shape==(5051,50,1536)
    truth=load_truth(train,a.data_root)
    y=np.zeros((len(train),50,13),bool)
    y.flat[truth.cells]=True
    rooms=np.array([c['cluster_id'].split('_mix')[0] for c in train])
    assert len(set(rooms))==9
    oof=np.full(y.shape,np.nan,np.float32)
    folds=[]
    msg('start',x.shape,len(set(rooms)),'training rooms, CPU threads',a.threads)
    for i,(dev,valid) in enumerate(GroupKFold(3).split(x,groups=rooms)):
        assert not set(rooms[dev]) & set(rooms[valid])
        checkpoint=a.dest/f'room_{i}.pt'
        msg('fold',i,'fit',len(dev),'held',len(valid))
        if not checkpoint.exists():
            model=fit(x[dev],y[dev],device='cpu',seed=202503+i,epochs=20)
            torch.save(model,checkpoint.with_suffix('.part'))
            checkpoint.with_suffix('.part').replace(checkpoint)
        model=torch.load(checkpoint,weights_only=True,map_location='cpu')
        oof[valid]=predict(model,x[valid],device='cpu')
        folds.append(dict(id=i,n_fit=len(dev),n_valid=len(valid),validation_rooms=sorted(set(rooms[valid])),
                   model=sha(checkpoint)))
        msg('fold done',i)
    assert np.isfinite(oof).all()
    config=rule_params(y,oof)
    msg('held-out event f1',np.round(config['f1'],3))
    msg('retrain on all 5051')
    model=fit(x,y,device='cpu',seed=202506,epochs=20)
    torch.save(model,a.dest/'head.pt')
    lock=dict(**identity,room_validation=folds,params=config,head=sha(a.dest/'head.pt'))
    with (a.dest/'locked.json').open('x') as f:json.dump(lock,f,indent=2,allow_nan=False)
    msg('locked',sha(a.dest/'locked.json'))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('manifest','cache','data-root','cache-proof','dest'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--threads',type=int,default=3)
    run(p.parse_args())
