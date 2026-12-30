"""ReCoOP event refinement. Only arrays from a single clip enter per-frame inference."""
import numpy as np

def rule_params(y,probs):
    """Use out-of-training-room probabilities only, with support measured in distinct clips."""
    if y.shape!=probs.shape or y.dtype!=bool or y.shape[1:]!=(50,13):raise ValueError('training axes')
    if not np.isfinite(probs).all() or not ((0<=probs)&(probs<=1)).all():raise ValueError('probabilities')
    counts=y.sum(1).astype(float)
    eff=counts.sum(0)**2/np.maximum(1,(counts**2).sum(0))
    f05=2*(y&(probs>.5)).sum((0,1))/np.maximum(1,(probs>.5).sum((0,1))+y.sum((0,1)))
    # F/(2) is a heuristic when probabilities are not calibrated for spatial hits.
    # Shrink toward 0.5 in low-support classes; cap threshold changes at 0.2.
    support=eff/(eff+12.)
    cutoff=.5-np.minimum(.20,.5*(1-f05)*.70*support)
    w=.4*f05*support
    return {k:v.tolist() for k,v in dict(f1=f05,effective=eff,cutoff=cutoff,mix=w).items()}

def decisions(views,sem,base_angle,params):
    """Use the two real viewpoints plus the frozen ONE-PEACE event head. No metadata."""
    p=views[...,:2].mean((1,4))
    if p.shape!=sem.shape or p.shape!=base_angle.shape:raise ValueError('alignment')
    if not np.isfinite(sem).all() or (sem<0).any() or (sem>1).any():raise ValueError('probabilities')
    cut=np.asarray(params['cutoff'],np.float32)
    w=np.asarray(params['mix'],np.float32)
    mixed=(1-w)*p+w*sem
    # When azimuth estimates disagree substantially, withhold the threshold relaxation.
    from calibrate import angle
    a,b=angle(views[:,0]),angle(views[:,1])
    q=np.exp(-0.5*((a-b)/20.)**2)
    relaxed=.5-q*(.5-cut)
    # Bilateral temporal averaging only within the five-second input.
    acc=base_angle.copy()
    den=np.ones_like(base_angle)
    for gap in (1,2,3,4):
        temporal=float(np.exp(-.5*(gap/2.)**2))
        for curr,other in [(slice(gap,None),slice(None,-gap)),(slice(None,-gap),slice(gap,None))]:
            step=base_angle[:,other]-base_angle[:,curr]
            weight=temporal*(mixed[:,other]**2)*np.exp(-.5*(step/10.)**2)
            acc[:,curr]+=weight*base_angle[:,other]
            den[:,curr]+=weight
    return {'Prior':(p>relaxed,base_angle),'Semantic':(mixed>.5,base_angle),'Joint':(mixed>relaxed,acc/den)}
