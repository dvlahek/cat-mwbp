#!/usr/bin/env python3
"""A17: exact partial feasibility and nonlinear critical-mode error bound."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar


def equilibrium(W,u,P,theta):
    # Batched damped Newton on atanh(h)-Wh=u+P theta; diagnostic oracle only.
    theta=np.atleast_1d(theta); rhs=u+theta[:,None]*P; n=len(P)
    h=np.zeros_like(rhs)
    for k in range(100):
        r=np.arctanh(h)-h@W-rhs; norm=np.max(abs(r),axis=1)
        if np.max(norm)<2e-14:return h
        J=np.eye(n)[None,:,:]/(1-h*h)[:,:,None]-W
        step=np.linalg.solve(J,r[...,None])[...,0]; a=np.ones(len(h));active=norm>=2e-14
        for _ in range(60):
            cand=h-a[:,None]*step;safe=np.max(abs(cand),axis=1)<1
            q=np.arctanh(np.clip(cand,-1+1e-15,1-1e-15))-cand@W-rhs
            good=(safe & (np.max(abs(q),axis=1)<=norm*(1-1e-4*a)+2e-14))|(~active)
            if np.all(good):break
            a[~good]*=.5
        else:raise RuntimeError('line search failed')
        h=np.where(active[:,None],cand,h)
    raise RuntimeError('Newton failed')


def problem(n,eps,kind,seed,target):
    rng=np.random.default_rng(seed);i=np.arange(n);S=np.zeros((n,n));S[i,(i-1)%n]=S[i,(i+1)%n]=.5
    if kind=='mixed':S=.5*S+.5*np.ones((n,n))/n
    W=(1-eps)*S;P=np.ones(n)/np.sqrt(n);u=rng.normal(size=n);u-=u.mean();u*=.02*np.sqrt(eps)/np.std(u)
    scale=np.sqrt(n)*eps**1.5; y=equilibrium(W,u,P,[.2*scale])[0]
    if target=='mixed':
        v=rng.normal(size=n);v-=v.mean();y=y+.15*np.sqrt(eps)*v/np.std(v)
    gap=float(np.linalg.eigvalsh(np.eye(n)-W)[1]);return W,P,u,y,scale,gap


def raw(W,u,h):return np.arctanh(h)-W@h-u

def simulate(W,P,u,y,method,steps,dt=.2):
    h=np.zeros_like(y);theta=0.;lam=np.zeros_like(h);a=raw(W,u,h);C=a-P*theta;hs=[h.copy()];ts=[theta];cs=[C.copy()]
    for _ in range(steps):
        v=lam-C; h=h+dt*(-(h-y)+v/(1-h*h)-W@v)
        if method=='joint':theta-=dt*(P@v)
        assert max(abs(h))<.95
        a=raw(W,u,h)
        if method=='eliminated':theta=float(P@a)
        C=a-P*theta;lam-=dt*C
        hs.append(h.copy());ts.append(theta);cs.append(C.copy())
    return np.array(hs),np.array(ts),np.array(cs)


def metrics(W,P,u,y,scale,gap,method,steps,oracle):
    hs,ts,cs=simulate(W,P,u,y,method,steps);eq=equilibrium(W,u,P,ts);e=np.linalg.norm(hs-eq,axis=1);r=np.linalg.norm(cs,axis=1)
    norm=np.linalg.norm(y);loss=np.sum((eq-y)**2,axis=1)/(norm*norm); optimum=oracle
    ratio=np.divide(e*gap,r,out=np.zeros_like(e),where=r>1e-9*norm)
    if method=='eliminated':
        assert np.max(abs(cs@P))<1e-12
        assert np.max(ratio)<=np.sqrt(len(P))+1e-5,(np.max(ratio),gap)
    excess=np.maximum(loss-optimum,0);bad=np.flatnonzero(excess>1e-4)
    settled=0 if len(bad)==0 else int(bad[-1]+1) if bad[-1]<steps else None
    return dict(method=method,peak_deployment_error=float(max(e)/norm),peak_deployed_loss=float(max(loss)),final_deployed_loss=float(loss[-1]),final_excess=float(excess[-1]),final_residual=float(r[-1]/norm),settled=settled,peak_gap_scaled_ratio=float(max(ratio)),graph_products=2*steps+1,scalar_reductions=steps)


def alignment_gate():
    n=12; w=np.ones(n)/np.sqrt(n); v=np.r_[np.ones(n//2),-np.ones(n//2)]/np.sqrt(n); S=np.ones((n,n))/n
    rows=[]
    for eps in (.1,.01,.001,.0001,.00001,.000001):
        W=(1-eps)*S
        for aligned in (True,False):
            P=w if aligned else (w+v)/np.sqrt(2)
            q=v if aligned else (w-v)/np.sqrt(2)
            # h=0, theta=0 and c=-u orthogonal to P. Same norm of residual,
            # different alignment. Scale keeps the critical equilibrium small.
            u=eps**1.5*q; eq=equilibrium(W,u,P,[0.])[0]
            assert abs(P@u)<1e-15
            ratio=float(np.linalg.norm(eq)/np.linalg.norm(u))
            if aligned:assert ratio<=np.sqrt(n)+1e-6
            else:assert ratio*eps>.5
            rows.append(dict(epsilon=eps,aligned=aligned,amplification=ratio,scaled_amplification=ratio*eps))
    return rows


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=Path('a17_results.json'));ap.add_argument('--steps',type=int,default=600);args=ap.parse_args();rows=[];checks=[]
    for eps in (.1,.01,.001,.00001):
        for kind in ('ring','mixed'):
            for seed in (170,171,172):
                for target in ('representable','mixed'):
                    W,P,u,y,scale,gap=problem(12,eps,kind,seed,target);norm=np.linalg.norm(y)
                    # Offline reference only; bounded scalar search, not a charged solver.
                    def fun(z):return float(np.sum((equilibrium(W,u,P,[z*scale])[0]-y)**2)/norm**2)
                    opt=minimize_scalar(fun,bounds=(-4,4),method='bounded',options={'xatol':1e-10});assert opt.success and abs(opt.x)<3.9
                    for method in ('joint','eliminated'):
                        rows.append(dict(epsilon=eps,kind=kind,seed=seed,target=target,gap=gap,oracle_loss=float(opt.fun),**metrics(W,P,u,y,scale,gap,method,args.steps,opt.fun)))
                    # Off-trajectory verification with large and small nonlinear states.
                    rng=np.random.default_rng(seed+1000);h=rng.uniform(-.7,.7,(40,len(P)))*np.geomspace(np.sqrt(eps),1,40)[:,None];a=np.arctanh(h)-h@W-u;t=a@P;c=a-t[:,None]*P;eq=equilibrium(W,u,P,t);ratio=np.linalg.norm(h-eq,axis=1)*gap/np.linalg.norm(c,axis=1);assert max(ratio)<=np.sqrt(len(P))+1e-5
                    checks.append(float(max(ratio)))
    pairs={}
    for r in rows:pairs.setdefault(tuple(r[k] for k in ('epsilon','kind','seed','target')), {})[r['method']]=r
    summary=[]
    for eps in (.1,.01,.001,.00001):
        g=[p for k,p in pairs.items() if k[0]==eps]
        for method in ('joint','eliminated'):
            rr=[p[method] for p in g];summary.append(dict(epsilon=eps,method=method,n=len(rr),median_peak_deployment_error=float(np.median([r['peak_deployment_error'] for r in rr])),median_peak_deployed_loss=float(np.median([r['peak_deployed_loss'] for r in rr])),median_final_excess=float(np.median([r['final_excess'] for r in rr])),settled=sum(r['settled'] is not None for r in rr),median_settled=float(np.median([r['settled'] for r in rr if r['settled'] is not None])) if any(r['settled'] is not None for r in rr) else None))
    alignment=alignment_gate()
    data=dict(alignment=alignment,status='A17_NONLINEAR_PROJECTION_PASS',steps=args.steps,rows=rows,summary=summary,off_trajectory_checks=40*len(checks),max_off_trajectory_gap_ratio=max(checks),max_trajectory_gap_ratio=max(r['peak_gap_scaled_ratio'] for r in rows if r['method']=='eliminated'))
    args.out.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');print(data['status'],len(rows),'trajectories',data['off_trajectory_checks'],'off-trajectory checks');print(json.dumps(summary,indent=2));print('max ratios',data['max_off_trajectory_gap_ratio'],data['max_trajectory_gap_ratio']);print('alignment',json.dumps(alignment,indent=2))
if __name__=='__main__':main()
