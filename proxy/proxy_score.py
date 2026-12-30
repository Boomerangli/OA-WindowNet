"""Score after locking all predictions. Re-score the original routed sparse prediction byte for byte."""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
from recmetrics import load_truth,score_arrays
from stereo_seld.paired_compare import scores
from score_semantic import METRICS,POLICIES,write,sparse,sha

def run(a):
    lock=json.loads((a.out/'locked.json').read_bytes())
    ref=json.loads((a.out/'predicted.json').read_bytes())
    assert ref['lock']==sha(a.out/'locked.json') and sha(a.manifest)==lock['manifest']
    for key in lock['variants']:assert sha(a.work/(key+'.npz'))==ref['variants'][key]['sha256']
    clips=json.loads(a.manifest.read_bytes())['splits']['dev_test']
    assert len(clips)==13786 and all(c['fold']==4 for c in clips)
    truth=load_truth(clips,a.data_root)
    assert len(truth.cells)==935869 and len(truth.keys)==78
    references=['Author','Routed','DualRange']
    reps=np.vstack([np.ones(78),np.random.default_rng(202503).multinomial(78,np.ones(78)/78,size=2000)])
    results=[];contrasts=[];points={}
    for label in references+lock['variants']:
        if label not in references or label=='Routed':
            pred=sparse(a.work/(label+'.npz'))
        for policy in POLICIES:
            name=label+'_'+policy+'.npz'
            if label in references:
                f=(a.upstream if label=='Author' else a.upstream/'router')/name
                with np.load(f) as z:keys,st=z['keys'],z['stats']
                if label=='Routed':
                    np.testing.assert_array_equal(st,score_arrays(truth,*pred,policy)[1])
            else:
                keys,st=score_arrays(truth,*pred,policy)
                np.savez_compressed(a.out/name,keys=keys,stats=st)
            np.testing.assert_array_equal(keys,truth.keys)
            pt=scores((reps@st.reshape(78,-1)).reshape(-1,8,13))
            points[label,policy]=pt
            results.append(dict(variant=label,policy=policy,**{k:float(v[0]) for k,v in pt.items()}))
            print(json.dumps(results[-1]),flush=True)
            if label not in references:
                for prior in references:
                    for k in METRICS:
                        delta=pt[k]-points[prior,policy][k]
                        lo,hi=np.percentile(delta[1:],[2.5,97.5])
                        contrasts.append(dict(variant=label,vs=prior,policy=policy,metric=k,diff=delta[0],
                                              lower=lo,upper=hi,draws=2000,seed=202503))
    write(a.out/'summary.csv',results);write(a.out/'paired.csv',contrasts)
    (a.out/'complete').write_text(ref['lock'])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('out','upstream','work','manifest','data-root'):p.add_argument('--'+k,type=Path,required=True)
    run(p.parse_args())
