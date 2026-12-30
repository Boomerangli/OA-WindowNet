"""Train the angular-window head on clean fold3 only. All evaluation rows hold out their entire room.
Three one-group estimators form the inner cross-validation. A different model, fitted on the other
two groups, supplies the outer validation predictions. Main inference uses a model fitted on all
5,051 examples. Neither stage opens any fold4 annotations.
"""
from pathlib import Path
import argparse,time,json,os
import numpy as np
import torch
from sklearn.model_selection import GroupKFold
from make_proxy import MANIFEST,sha,msg,safe_file,calibrated_data
import sector_head as sh

def assign(clips):
    labels=np.array([r['cluster_id'].split('_mix')[0] for r in clips])
    assert len(np.unique(labels))==9
    ids=np.full(len(clips),-1,int)
    for k,(tr,va) in enumerate(GroupKFold(3).split(labels,groups=labels)):
        assert set(labels[tr]).isdisjoint(labels[va])
        ids[va]=k
    assert (ids>=0).all()
    return labels,ids

def clean(features):
    x=np.empty((5051,7,251,64),np.float32)
    y=np.empty((5051,50,6,4,13),np.float32)
    lo=0
    for d,step in (('inner_val',1),('inner_train',8)):
        ix=np.load(features/f'feats_{d}.npy',mmap_mode='r')[::step]
        target=np.load(features/f'labels_{d}.npy',mmap_mode='r')[::step]
        hi=lo+len(ix)
        x[lo:hi]=ix;y[lo:hi]=target
        lo=hi
    assert lo==len(x)
    return x,y
def run(a):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    groups=calibrated_data(a)
    labels,split=assign(groups['cal'])
    proof=json.loads(a.proof.read_bytes())['bytes_verified']
    assert sha(a.cache/'emb/cal.npy')==proof['emb/cal.npy']
    assert np.load(a.cache/'emb/cal_done.npy').all()
    emb=np.load(a.cache/'emb/cal.npy',mmap_mode='r')
    folder=a.out/'sector';folder.mkdir(exist_ok=True)
    spec={'manifest':MANIFEST,'folds':[3],'cal':len(split),'seed':202603,'epochs':a.epochs,
          'head':sha(Path(sh.__file__)),'training':sha(__file__),'semantic':proof['emb/cal.npy'],
          'group_rooms':[sorted(set(labels[split==i])) for i in range(3)],'torch':str(torch.__version__)}
    safe_file(folder/'spec.json',spec)
    indices=[(f'single{i}',np.flatnonzero(split==i)) for i in range(3)]
    indices.extend([(f'leave{i}',np.flatnonzero(split!=i)) for i in range(3)])
    indices.append(('all',np.arange(len(split))))
    if a.stage=='fit':
        x,y=clean(a.features)
        for i,(name,rows) in enumerate(indices):
            ck=folder/(name+'.pt')
            if ck.exists():
                meta=json.loads(ck.with_suffix('.json').read_bytes())
                assert sha(ck)==meta['sha256']
                continue
            msg('Fitting sector head',name,len(rows))
            model=sh.fit(x[rows],emb[rows],y[rows],device='cuda',seed=202603+i,epochs=a.epochs)
            temp=ck.with_suffix('.part');torch.save(model,temp)
            row=dict(sha256=sha(temp),name=name,seed=202603+i,rooms=sorted(set(labels[rows])),n_train=len(rows))
            safe_file(ck.with_suffix('.json'),row)
            temp.replace(ck)
            torch.cuda.empty_cache()
            msg('Fitted',name,len(rows),'peak',round(torch.cuda.max_memory_allocated()/1e9,3))
        safe_file(folder/'fit_complete.json',{k:sha(folder/(k+'.pt')) for k,_ in indices})
    else:
        hashes=json.loads((folder/'fit_complete.json').read_bytes())
        def model(key):
            ck=folder/(key+'.pt');assert sha(ck)==hashes[key]
            return torch.load(ck,weights_only=True,map_location='cpu')
        if a.stage=='mix':
            assert json.loads((a.out/'mix_complete.json').read_bytes())['semantic_sha256']==sha(a.work/'mix_sem.npy')
            assert json.loads((a.out/'mix_x.json').read_bytes())['array']==sha(a.work/'mix_x.npy')
            plan=json.loads((a.out/'mixtures.json').read_bytes())
            assert len(plan)==len(split) and all(row['a']==i and labels[i]==labels[row['b']] for i,row in enumerate(plan))
            x=np.load(a.work/'mix_x.npy',mmap_mode='r')
            e=np.load(a.work/'mix_sem.npy',mmap_mode='r')
            digests={}
            for name,rows in indices[:-1]:
                left=np.setdiff1d(np.arange(len(split)),rows)
                assert not set(labels[rows])&set(labels[left])
                file=a.work/(name+'_sector.npy')
                msg('Held-room predictions',name,len(left))
                prediction=sh.predict(model(name),x[left],e[left],device='cuda').astype(np.float16)
                np.save(file,prediction)
                digests[name]=sha(file)
            safe_file(folder/'proxy_outputs.json',digests)
        elif a.stage=='test':
            assert (a.out/'locked.json').is_file()
            assert sha(a.cache/'emb/test.npy')==proof['emb/test.npy']
            x=np.load(a.features/'feats_dev_test.npy',mmap_mode='r')
            e=np.load(a.cache/'emb/test.npy',mmap_mode='r')
            assert len(x)==len(e)==13786
            f=a.work/'sector_test.npy'
            result=np.lib.format.open_memmap(f,mode='w+',shape=(len(x),50,13,37),dtype=np.float16)
            trained=model('all')
            for i in range(0,len(x),768):
                sl=slice(i,i+768)
                result[sl]=sh.predict(trained,x[sl],e[sl],device='cuda')
                msg('Sector rows',min(len(x),i+768))
            result.flush()
            safe_file(folder/'test_scores.json',dict(sha256=sha(f),state=hashes['all']))
    msg('Done',a.stage)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--stage',choices=['fit','mix','test'],required=True)
    for k in ['features','cache','manifest','proof','work','out']:
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--epochs',type=int,default=20)
    run(p.parse_args())
