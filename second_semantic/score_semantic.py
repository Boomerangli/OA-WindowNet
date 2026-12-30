"""Evaluate only immutable sparse predictions. The scoring process cannot tune the activity head."""
from pathlib import Path
import argparse,hashlib,json,time,csv
import numpy as np
from recmetrics import load_truth,score_arrays
from stereo_seld.paired_compare import scores

METRICS=['f20_pct','doae_deg','diste_m','rde_ratio']
POLICIES=['full_50_frames','official_compat']
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(path,rows):
    with path.open('w',newline='',encoding='utf8') as f:
        out=csv.DictWriter(f,fieldnames=rows[0].keys())
        out.writeheader();out.writerows(rows)
def sparse(p):
    a=np.zeros((13786,50,13),bool)
    az=np.zeros(a.shape,np.float32);m=np.zeros(a.shape,np.float32)
    with np.load(p,allow_pickle=False) as f:
        ix=f['indices']
        assert np.all(np.diff(ix)>0) and 0<=ix[0]<=ix[-1]<a.size
        a.flat[ix]=True
        az.flat[ix]=f['azimuth'];m.flat[ix]=f['meters']
    return a,az,m
def run(a):
    lock=json.loads((a.model/'locked.json').read_bytes())
    proof=json.loads((a.model/'predicted.json').read_bytes())
    assert lock['primary']=='Joint' and lock['folds']==[3] and sha(a.model/'locked.json')==proof['lock']
    assert set(proof['variants'])=={'AcousticMoment','Prior','Semantic','Joint'}
    for name,v in proof['variants'].items():assert sha(a.work/(name+'.npz'))==v['sha256']
    assert sha(a.manifest)==lock['manifest']
    clips=json.loads(a.manifest.read_bytes())['splits']['dev_test']
    assert all(c['fold']==4 for c in clips) and len(clips)==13786
    truth=load_truth(clips,a.data_root)
    assert len(truth.keys)==78 and len(truth.cells)==935869
    w=np.vstack([np.ones(78),np.random.default_rng(202503).multinomial(78,np.ones(78)/78,size=2000)])
    rows=[];pairs=[];points={}
    for name in ['Author','AcousticMoment','Prior','Semantic','Joint']:
        if name!='Author':pred=sparse(a.work/(name+'.npz'))
        for policy in POLICIES:
            if name=='Author':
                with np.load(a.upstream/('Author_'+policy+'.npz')) as f:keys,st=f['keys'],f['stats']
            else:
                keys,st=score_arrays(truth,*pred,policy)
                if name=='AcousticMoment':
                    with np.load(a.upstream/(name+'_'+policy+'.npz')) as f:
                        np.testing.assert_array_equal(keys,f['keys'])
                        np.testing.assert_array_equal(st,f['stats'])
                else:np.savez_compressed(a.model/(name+'_'+policy+'.npz'),keys=keys,stats=st)
            np.testing.assert_array_equal(keys,truth.keys)
            pt=scores((w@st.reshape(78,-1)).reshape(-1,8,13))
            points[name,policy]=pt
            if name!='Author':
                rows.append(dict(variant=name,policy=policy,**{k:float(v[0]) for k,v in pt.items()}))
                print(json.dumps(rows[-1]),flush=True)
            if name not in ('Author','AcousticMoment'):
                for ref in ('AcousticMoment','Author'):
                    for k in METRICS:
                        diff=pt[k]-points[ref,policy][k]
                        lo,hi=np.percentile(diff[1:],[2.5,97.5])
                        pairs.append(dict(variant=name,vs=ref,policy=policy,metric=k,diff=diff[0],
                                          lower=lo,upper=hi,draws=2000,seed=202503))
    write(a.model/'summary.csv',rows);write(a.model/'paired.csv',pairs)
    (a.model/'complete').write_text(proof['lock'])
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ('model','manifest','work','upstream','data-root'):p.add_argument('--'+flag,type=Path,required=True)
    run(p.parse_args())
