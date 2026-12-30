"""Train additional ReCoOP heads on fold3. No test labels/predictions here."""
from pathlib import Path
import json,joblib,sys,time,argparse
import numpy as np
from threadpoolctl import threadpool_limits
from score_semantic import sha
MANIFEST='bcaac1f948d8d38b7ac22100f8da18b57c4f380acfdc3828c0f59f114334f3bf'

def run(a):
    assert sha(a.features/'split_manifest.json')==MANIFEST
    data=json.loads((a.features/'split_manifest.json').read_bytes())['splits']
    keep={k:data[k] for k in ['inner_val','inner_train']}
    del data
    assert sum(map(len,keep.values()))==16214
    assert all(c['fold']==3 for clips in keep.values() for c in clips)
    a.dest.mkdir(exist_ok=True)
    target=a.dest/(a.kind+'.joblib')
    if (a.dest/'locked.json').exists() or target.is_file():raise ValueError('do not overwrite existing model')
    with threadpool_limits(limits=3):
        print('begin',a.kind,time.strftime('%T'),flush=True)
        if a.kind=='direction':
            import spatial_cv
            model,report=spatial_cv.train(a.features,keep)
        else:
            import range_teacher
            model,report=range_teacher.fit(a.features,keep)
        joblib.dump(model,target,compress=3)
    print('trained',a.kind,time.strftime('%T'),flush=True)
    report['checkpoint_sha256']=sha(target)
    (a.dest/(a.kind+'_validation.json')).write_text(json.dumps(report,indent=2,allow_nan=False,default=lambda v:v.tolist()),encoding='utf8')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--features',type=Path,required=True)
    p.add_argument('--dest',type=Path,required=True)
    p.add_argument('--kind',choices=['direction','range'],required=True)
    run(p.parse_args())
