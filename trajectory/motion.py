"""Track-level consistency for ReCoOP static and moving events. Each clip is independent."""
from pathlib import Path
import numpy as np
import argparse,sys,os,json
from score_semantic import sha,write,sparse,METRICS,POLICIES
from recmetrics import load_truth,score_arrays
from stereo_seld.paired_compare import scores
from learn_transfer import MANIFEST
from calibrate import angle
BASE=('Author','EnergyAcousticMoment','Direction')
NEW=('RangeTrack','Track','TrackMedian')

def stats(a):
    p=a.features/'split_manifest.json'
    assert sha(p)==MANIFEST
    splits=json.loads(p.read_bytes())['splits']
    byclass=[[] for _ in range(13)]
    n=0
    lag=10
    for stage in ('inner_val','inner_train'):
        clips=splits[stage]
        assert all(c['fold']==3 for c in clips)
        data=np.load(a.features/('labels_'+stage+'.npy'),mmap_mode='r')
        assert len(data)==len(clips)
        n+=len(data)
        for lo in range(0,len(data),160):
            y=data[lo:lo+160]
            active=y[:,:,:,0,:]>.5
            good=(active.sum(2)==1)&active[:,:,0,:]&(y[:,:,0,3,:]>0)
            direction=np.rad2deg(np.arctan2(y[:,:,0,2,:],y[:,:,0,1,:]))
            log_d=np.log(y[:,:,0,3,:].clip(.01))
            windows=np.lib.stride_tricks.sliding_window_view(good,lag+1,axis=1).all(-1)
            for k in range(13):
                m=windows[:,:,k]
                if not m.any():continue
                diffs=np.column_stack([np.abs(v[:,lag:,k]-v[:,:-lag,k])[m] for v in (direction,log_d)])
                byclass[k].append(diffs)
    assert n==16214
    combined=np.concatenate([np.concatenate(part) for part in byclass if part])
    parent=np.quantile(combined,.75,axis=0)
    rows=[]
    for part in byclass:
        if part:
            v=np.concatenate(part)
            q=np.quantile(v,.75,axis=0)
            total=len(v)
        else:total=0;q=parent.copy()
        shrink=total/(total+1000)
        theta,d=shrink*q+(1-shrink)*parent
        width=np.clip(9/(1+theta/10+d/.2),2,9)
        rows.append(dict(count=total,angle_delta_75=float(theta),log_distance_delta_75=float(d),width_frames=float(width)))
    return rows

def track(on,az,dist,view,width):
    if not np.isfinite(az).all() or not np.isfinite(dist).all() or (dist[on]<0).any():
        raise ValueError('Input prediction error')
    p=view[...,:2].mean((1,4))
    disagreement=np.abs(angle(view[:,0])-angle(view[:,1]))
    reliability=np.maximum(.04,p**2)*(.35+.65*np.exp(-.5*(disagreement/20)**2))
    output_angle=az.copy();harmonic=dist.copy();median=dist.copy()
    # Active events must stay within one run. Never bridge a non-active gap or clip boundary.
    run=(~on).cumsum(axis=1,dtype=np.int16)
    ix=np.flatnonzero(on)
    for start in range(0,len(ix),32768):
        b,t,k=np.unravel_index(ix[start:start+32768],on.shape)
        offsets=np.arange(-15,16)[None,:]
        times=t[:,None]+offsets
        u=times.clip(0,49)
        row=b[:,None];col=k[:,None]
        mask=(times==u)&on[row,u,col]&(run[row,u,col]==run[b,t,k,None])
        theta=az[row,u,col]
        r=dist[row,u,col].clip(.01)
        centre=az[b,t,k,None]
        quality=reliability[row,u,col]
        temporal=np.exp(-.5*(offsets/width[k,None])**2)
        spatial=1/(1+np.square((theta-centre)/20.))
        w=quality*temporal*spatial*mask
        # An initial robust centre followed by one bounded angular update.
        centre2=(w*theta).sum(1)/w.sum(1)
        w2=quality*temporal*mask/(1+np.square((theta-centre2[:,None])/15.))
        adjusted=(w2*theta).sum(1)/w2.sum(1)
        output_angle[b,t,k]=adjusted.clip(centre[:,0]-10,centre[:,0]+10)
        # For relative-error loss weight candidate distances by their reciprocal.
        inv=w2/r
        h=w2.sum(1)/inv.sum(1)
        order=np.argsort(r,axis=1)
        cumulative=np.take_along_axis(inv,order,axis=1).cumsum(axis=1)
        pos=np.argmax(cumulative>=cumulative[:,-1:]*.5,axis=1)
        idx=np.arange(len(pos))
        med=r[idx,order[idx,pos]]
        harmonic[b,t,k]=h
        median[b,t,k]=med
    return harmonic,output_angle,median

def freeze(a):
    a.dest.mkdir(exist_ok=True)
    assert sha(a.physics/'locked.json')==(a.physics/'complete').read_text().strip()
    lock=dict(manifest=MANIFEST,folds=[3],n_train=16214,primary='Track',variants=NEW,
              protocol='motion-v1',exploratory=True,source=sha(Path(__file__)),
              predictions=sha(a.physics/'predicted.json'),motion=stats(a))
    with (a.dest/'locked.json').open('x') as f:json.dump(lock,f,indent=2)
    print('Locked',sha(a.dest/'locked.json'),flush=True)
    print('Widths',np.round([r['width_frames'] for r in lock['motion']],2),flush=True)
def predict(a):
    lock=json.loads((a.dest/'locked.json').read_bytes())
    assert lock['source']==sha(Path(__file__)) and lock['predictions']==sha(a.physics/'predicted.json')
    f=a.work/'Direction.npz'
    assert sha(f)==json.loads((a.physics/'predicted.json').read_bytes())['outputs']['Direction']['digest']
    snap=json.loads((a.sem/'predicted.json').read_bytes())['geometry']
    assert sha(a.cache/'out/test_views.npy')==snap['cache']
    x=np.load(a.cache/'out/test_views.npy',mmap_mode='r')
    active,az,d=sparse(f)
    h,ang,med=track(active,az,d,x,np.array([v['width_frames'] for v in lock['motion']]))
    files={}
    for v,theta,metre in zip(NEW,[az,ang,ang],[h,h,med]):
        dst=a.work/(v+'.npz')
        ix=np.flatnonzero(active).astype(np.int32)
        np.savez(dst,indices=ix,azimuth=theta.flat[ix],meters=metre.flat[ix])
        files[v]=sha(dst)
    with (a.dest/'predicted.json').open('x') as out:json.dump(dict(source=sha(a.dest/'locked.json'),files=files),out,indent=2)
    print('All estimates fixed',flush=True)
def evaluate(a):
    frozen=json.loads((a.dest/'predicted.json').read_bytes())
    assert frozen['source']==sha(a.dest/'locked.json')
    for name in NEW:assert sha(a.work/(name+'.npz'))==frozen['files'][name]
    p=a.features/'split_manifest.json'
    assert sha(p)==MANIFEST
    clips=json.loads(p.read_bytes())['splits']['dev_test']
    assert len(clips)==13786 and all(c['fold']==4 for c in clips)
    truth=load_truth(clips,a.data_root)
    assert len(truth.cells)==935869 and len(truth.keys)==78
    w=np.vstack([np.ones(78),np.random.default_rng(202503).multinomial(78,np.ones(78)/78,size=2000)])
    summaries=[];pairs=[];points={}
    for name in BASE+NEW:
        for policy in POLICIES:
            f=name+'_'+policy+'.npz'
            if name in NEW:
                keys,st=score_arrays(truth,*sparse(a.work/(name+'.npz')),policy)
                np.savez_compressed(a.dest/f,keys=keys,stats=st)
            else:
                parent=dict(Author=a.upstream,Direction=a.physics,EnergyAcousticMoment=a.energy)[name]
                with np.load(parent/f) as file:keys,st=file['keys'],file['stats']
            np.testing.assert_array_equal(keys,truth.keys)
            pt=scores((w@st.reshape(78,-1)).reshape(-1,8,13))
            points[name,policy]=pt
            summaries.append(dict(variant=name,policy=policy,**{k:float(v[0]) for k,v in pt.items()}))
            print(json.dumps(summaries[-1]),flush=True)
            if name in NEW:
                for ref in BASE:
                    for k in METRICS:
                        diff=pt[k]-points[ref,policy][k]
                        lo,hi=np.percentile(diff[1:],[2.5,97.5])
                        pairs.append(dict(variant=name,vs=ref,policy=policy,metric=k,diff=diff[0],lower=lo,upper=hi,draws=2000,seed=202503))
    write(a.dest/'summary.csv',summaries);write(a.dest/'paired.csv',pairs)
    (a.dest/'complete').write_text(frozen['source'])
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for k in ('features','work','cache','dest','sem','energy','physics','upstream','data-root'):
        ap.add_argument('--'+k,type=Path,required=k in ('dest','physics'))
    ap.add_argument('--stage',choices=['fit','predict','test'],required=True)
    a=ap.parse_args()
    assert (a.stage=='test')==(a.data_root is not None)
    {'fit':freeze,'predict':predict,'test':evaluate}[a.stage](a)
