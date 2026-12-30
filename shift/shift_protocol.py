"""Secondary, fixed ReCoOP time-shift experiment. The preregistered primary comparison is unchanged.
No fold4 labels are opened in fit. Fit the new calibrator on fold3, retaining every result.
"""
import argparse,hashlib,json,joblib,sys,time,csv
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from evaluate import train,hashfile,writecsv,jsonable,POLICIES,METS
from recmetrics import load_truth,score_arrays
from calibrate import aggregate,temporal,decode,fit
from activity import select_activity
from refine import refine
from stereo_seld.paired_compare import scores
from sklearn.model_selection import GroupKFold
from refine import _subset

MANIFEST='bcaac1f948d8d38b7ac22100f8da18b57c4f380acfdc3828c0f59f114334f3bf'
STAGES={'cal':5051,'test':13786}
NAMES=('Author','Complete','TimeMix','TimeCal','TimeComplete')
def combine(x,y):
    """Mixture per view, ignoring the rotated input's artificial clip boundaries for frames 24,25."""
    if x.shape!=y.shape or x.shape[1:]!=(2,50,13,5):raise ValueError('misaligned views')
    if not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError('missing prediction')
    time=np.arange(50,dtype=np.float32)
    q=(.5*np.clip((np.abs(time-24.5)-.5)/5,0,1))[None,None,:,None]
    z=np.empty_like(x)
    for c in (0,1):
        z[...,c]=(1-q)*x[...,c]+q*y[...,c]
    for c,p in ((2,0),(3,0),(4,1)):
        den=z[...,p]
        num=(1-q)*x[...,p]*x[...,c]+q*y[...,p]*y[...,c]
        z[...,c]=np.divide(num,den,out=x[...,c].copy(),where=den>1e-8)
    z[:,:,24:26]=x[:,:,24:26]
    return z

def check(args,s):
    matrices=[]
    for directory in (args.base,args.shifted):
        flags=np.load(directory/(s+'_done.npy'))
        if flags.shape!=(STAGES[s],) or not (flags==1).all():raise ValueError('incomplete '+s)
        v=np.load(directory/(s+'_views.npy'),mmap_mode='r')
        if v.shape!=(STAGES[s],2,50,13,5) or v.dtype!=np.float32:raise ValueError('wrong shape')
        matrices.append(v)
    return matrices

def prepared(args,s):
    a,b=check(args,s)
    p=args.folder/(s+'_views.npy')
    tmp=p.with_suffix('.building')
    x=np.lib.format.open_memmap(tmp,mode='w+',shape=a.shape,dtype=a.dtype)
    for i in range(0,len(a),128):x[i:i+128]=combine(a[i:i+128],b[i:i+128])
    x.flush()
    del x
    tmp.replace(p)
    np.save(args.folder/(s+'_done.npy'),np.ones(len(a),'uint8'))
    return a,np.load(p,mmap_mode='r')
def validation(truth,a,m):
    # This comparison estimates the effect of time context before residual learning.
    # Refit all thresholds on every inner training split to avoid validating the training threshold.
    results={}
    for name,x in [('OriginalCalibrated',a),('TimeCal',m)]:
        tally=np.zeros((8,13))
        for tr,va in GroupKFold(3).split(x,groups=truth.cluster):
            assert not set(truth.cluster[tr])&set(truth.cluster[va])
            cfg=fit(x[tr],_subset(truth,tr))
            _,st=score_arrays(_subset(truth,va),*decode(x[va],'Calibrated',cfg))
            tally+=st.sum(0)
        results[name]={k:v[0] for k,v in scores(tally[None]).items()}
        print('fold3 OOF',name,results[name],flush=True)
    return results
def lock(args,clips):
    assert len(clips)==5051 and all(z['fold']==3 for z in clips)
    if (args.folder/'shift_lock.json').exists():raise FileExistsError('locked')
    assert (args.base/'frozen.json').is_file()
    x,m=prepared(args,'cal')
    heldout=validation(load_truth(clips,args.data_root),x,m)
    train(args,clips)
    proof=dict(folds=[3],n_cal=len(clips),manifest=MANIFEST,baseline=hashfile(args.base/'frozen.json'),
        candidate=hashfile(args.folder/'frozen.json'),shift_data=hashfile(args.shifted/'cal_views.npy'),
        shifted_identity=hashfile(args.shifted/'shift_identity.json'),source=hashfile(Path(__file__)),
        version='half-roll-v1',test_variants=NAMES,primary='Complete',secondary='TimeComplete',
        fold3_validation=heldout)
    (args.folder/'shift_lock.json').write_text(json.dumps(proof,default=jsonable,indent=2))
    print('Shift calibration locked',hashfile(args.folder/'shift_lock.json'),flush=True)
def params(directory):
    cfg=json.loads((directory/'frozen.json').read_text())
    assert cfg['manifest']==MANIFEST and cfg['folds']==[3]
    assert cfg['model_sha256']==hashfile(directory/'fitted.joblib')
    assert cfg['cal_views']==hashfile(directory/'cal_views.npy')
    return joblib.load(directory/'fitted.joblib')
def complete(x,parameters):
    cfg,spatial,activity=parameters
    _,a,d=refine(x,cfg,spatial)
    return select_activity(x,cfg,activity),a,d
def test(args,clips):
    assert len(clips)==13786 and all(z['fold']==4 for z in clips)
    proof=json.loads((args.folder/'shift_lock.json').read_text())
    assert proof['baseline']==hashfile(args.base/'frozen.json') and proof['candidate']==hashfile(args.folder/'frozen.json')
    assert proof['shift_data']==hashfile(args.shifted/'cal_views.npy')
    assert proof['source']==hashfile(Path(__file__)) and proof['shifted_identity']==hashfile(args.shifted/'shift_identity.json')
    assert (args.base/'audit/complete').read_text().strip()==proof['baseline']
    assert list(NAMES)==proof['test_variants']
    x,m=prepared(args,'test')
    orig=params(args.base)
    model=params(args.folder)
    truth=load_truth(clips,args.data_root)
    assert len(truth.keys)==78 and len(truth.cells)==935869
    def predictions():
        yield 'Author',decode(x,'Author',orig[0])
        yield 'Complete',complete(x,orig)
        yield 'TimeMix',decode(m,'Temporal',model[0])
        yield 'TimeCal',decode(m,'Calibrated',model[0])
        yield 'TimeComplete',complete(m,model)
    root=args.folder/'extra'
    root.mkdir(exist_ok=True)
    summary=[];paired=[];points={}
    n=len(truth.keys)
    samples=np.vstack([np.ones(n),np.random.default_rng(202503).multinomial(n,np.ones(n)/n,size=2000)])
    for name,p in predictions():
        for policy in POLICIES:
            keys,st=score_arrays(truth,*p,policy)
            if name in ('Author','Complete'):
                with np.load(args.base/'audit'/(name+'_'+policy+'.npz')) as z:
                    np.testing.assert_array_equal(keys,z['keys'])
                    np.testing.assert_allclose(st,z['stats'],rtol=1e-10,atol=1e-9)
            np.savez_compressed(root/(name+'_'+policy+'.npz'),keys=keys,stats=st)
            sc=scores((samples@st.reshape(n,-1)).reshape(-1,8,13))
            points[name,policy]=sc
            summary.append(dict(variant=name,policy=policy,nclips=13786,nclusters=n,**{k:v[0] for k,v in sc.items()}))
            print(summary[-1],flush=True)
            for ref in ('Author','Complete'):
                if name in ('Author','Complete'):continue
                for met in METS:
                    delta=sc[met]-points[ref,policy][met]
                    lo,hi=np.nanpercentile(delta[1:],[2.5,97.5])
                    paired.append(dict(variant=name,vs=ref,metric=met,policy=policy,diff=delta[0],
                       lower=lo,upper=hi,draws=2000,seed=202503))
    writecsv(root/'summary.csv',summary)
    writecsv(root/'paired.csv',paired)
    (root/'complete').write_text(hashfile(args.folder/'shift_lock.json'))
def main():
    p=argparse.ArgumentParser()
    for arg in ['base','shifted','folder','manifest','data-root']:
        p.add_argument('--'+arg,type=Path,required=True)
    p.add_argument('--stage',choices=['fit','test'],required=True)
    args=p.parse_args()
    assert len({q.resolve() for q in [args.base,args.shifted,args.folder]})==3
    args.folder.mkdir(exist_ok=True,parents=True)
    assert hashfile(args.manifest)==MANIFEST
    sets=json.loads(args.manifest.read_text())['splits']
    with threadpool_limits(limits=4):
        if args.stage=='fit':lock(args,sets['inner_val']+sets['inner_train'][::8])
        else:test(args,sets['dev_test'])
if __name__=='__main__':main()
