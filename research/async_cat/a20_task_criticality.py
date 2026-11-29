#!/usr/bin/env python3
"""A20: exact task sensitivity, curvature and goal-oriented adjoint bounds."""
import argparse,json
from pathlib import Path
import numpy as np


def model(n,eps,seed,kind):
    rng=np.random.default_rng(seed);w=np.ones(n)/np.sqrt(n);Pi=np.eye(n)-np.outer(w,w)
    i=np.arange(n);S=np.zeros((n,n));S[i,(i-1)%n]=S[i,(i+1)%n]=.5
    if kind=='mixed':S=.5*S+.5*np.outer(w,w)
    W=(1-eps)*S;h=np.sqrt(eps)*rng.uniform(-.4,.4,n)
    J=np.diag(1/(1-h*h))-W;V=np.linalg.qr(np.column_stack([w,np.eye(n)[:,:n-1]]))[0][:,1:]
    C=V.T@J@V;Ci=V@np.linalg.solve(C,V.T);a=float(w@J@w);b=Pi@J@w
    u=w-Ci@b;delta=float(a-b@Ci@b);mu=float(np.linalg.eigvalsh(np.eye(n)-W)[1])
    assert delta>=eps*(1-1e-10) and np.linalg.norm(J@u-delta*w)<1e-12
    assert np.linalg.norm(Ci+np.outer(u,u)/delta-np.linalg.inv(J),2)<=1e-8/eps
    # P and R have controlled alignment with the exact pole residue u.
    U=np.linalg.qr(np.column_stack([u,rng.normal(size=(n,3))]))[0];unit=u/np.linalg.norm(u)
    return rng,w,Pi,W,h,J,Ci,a,b,u,delta,mu,unit,U[:,1:]


def maps(unit,V,eps,ap,ar):
    P=np.column_stack([V[:,0]+eps**ap*unit,V[:,1]])
    R=np.stack([V[:,0]+eps**ar*unit,V[:,1]])
    return P,R


def equilibrium(W,d,h):
    h=h.copy()
    for _ in range(50):
        f=np.arctanh(h)-W@h-d
        if np.linalg.norm(f,np.inf)<2e-15:return h
        J=np.diag(1/(1-h*h))-W;p=np.linalg.solve(J,f);s=1.
        while np.max(abs(h-s*p))>=.99 or np.linalg.norm(np.arctanh(h-s*p)-W@(h-s*p)-d)>np.linalg.norm(f):
            s*=.5
            if s<1e-8:raise RuntimeError('Newton safeguard')
        h-=s*p
    raise RuntimeError('Newton cap')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=Path('a20_results.json'));args=ap.parse_args()
    rows=[];checks=[];fd=[];cancel=[];exponents=(0.,.25,.5,.75,1.,1.5)
    for kind in ('ring','mixed'):
        for seed in (200,201):
            for eps in np.logspace(-1,-7,7):
                rng,w,Pi,W,h,J,Ci,a,b,u,delta,mu,unit,V=model(24,eps,seed,kind)
                for p in exponents:
                    for q in exponents:
                        P,R=maps(unit,V,eps,p,q);B=R@np.linalg.solve(J,P);regular=R@Ci@P;pole=np.outer(R@u,u@P)/delta
                        err=np.linalg.norm(B-regular-pole,2);assert err<1e-8*max(1,np.linalg.norm(B,2))
                        H=B.T@B;gain=float(np.linalg.norm(B,2));curv=float(np.linalg.eigvalsh(H)[-1]);assert abs(curv-gain*gain)<1e-10*max(1,curv)
                        rows.append(dict(kind=kind,seed=seed,epsilon=float(eps),p=p,q=q,gain=gain,curvature=curv,pole=float(np.linalg.norm(pole,2)),regular=float(np.linalg.norm(regular,2)),relative_identity_error=float(err/max(1,gain))))
                        # General full-gradient bound from A19, at a frozen equilibrium.
                        G=P.T;source=R.T@np.array([.7,-.2]);Hmap=(G-np.outer(G@w,b)/a)@Pi
                        for mode in ('mixed','transverse'):
                            e=rng.normal(size=len(w));e=e if mode=='mixed' else e-w*float(w@J@e)/a
                            r=J@e;r0=float(w@r);rp=Pi@r;Ez=np.linalg.norm(rp-b*r0/a)/mu
                            cert=np.linalg.norm(G@w)*abs(r0)/a+np.linalg.norm(Hmap,2)*Ez;actual=np.linalg.norm(G@e)
                            naive=np.linalg.norm(G,2)*np.linalg.norm(r)/eps
                            assert actual<=cert+1e-8*max(1,actual)
                            checks.append(dict(epsilon=float(eps),mode=mode,actual=float(actual),bound=float(cert),naive=float(naive)))
                # At identical state, two opposing loss residuals cancel exactly, while GN adds.
                P,R=maps(unit,V,eps,0.,0.);B=R@np.linalg.solve(J,P);res=np.array([1.,0.]);g=B.T@res
                cancel.append(dict(kind=kind,seed=seed,epsilon=float(eps),batch_gradient=float(np.linalg.norm(g-g)),individual_gradient=float(np.linalg.norm(g)),gn_curvature=float(np.linalg.eigvalsh(B.T@B)[-1])))
                if eps>=.000999 and seed==200:
                    drive=np.arctanh(h)-W@h;target=R@h;step=1e-3*eps**1.5
                    # Actual nonlinear output derivative and zero-residual loss Hessian.
                    hp=equilibrium(W,drive+step*P[:,0],h);hm=equilibrium(W,drive-step*P[:,0],h)
                    sens=R@(hp-hm)/(2*step);loss_curv=(np.linalg.norm(R@hp-target)**2+np.linalg.norm(R@hm-target)**2)/(2*step**2)
                    e1=float(np.linalg.norm(sens-B[:,0])/np.linalg.norm(B[:,0]));e2=float(abs(loss_curv-(B.T@B)[0,0])/(B.T@B)[0,0])
                    assert e1<1e-4 and e2<1e-4
                    fd.append(dict(kind=kind,epsilon=float(eps),sensitivity_relative_error=e1,curvature_relative_error=e2))
    slopes=[]
    for p in exponents:
        for q in exponents:
            subset=[r for r in rows if r['kind']=='mixed' and r['seed']==200 and r['p']==p and r['q']==q][-4:]
            exponent=-float(np.polyfit(np.log([r['epsilon'] for r in subset]),np.log([r['gain'] for r in subset]),1)[0]);expected=max(0,1-p-q)
            assert abs(exponent-expected)<.05,(p,q,exponent,expected)
            slopes.append(dict(p=p,q=q,observed=exponent,expected=expected))
    data=dict(status='A20_TASK_CRITICALITY_PASS',rows=rows,gradient_checks=checks,cancellation=cancel,finite_difference=fd,slopes=slopes)
    args.out.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');print(data['status'],len(rows),'sensitivity cases',len(checks),'certificate checks',len(fd),'finite differences')
    print('max slope error',max(abs(r['observed']-r['expected']) for r in slopes));print('max FD error',max(max(r['sensitivity_relative_error'],r['curvature_relative_error']) for r in fd))
    for eps in (1e-1,1e-4,1e-7):
        for mode in ('mixed','transverse'):
            rr=[r for r in checks if np.isclose(r['epsilon'],eps,rtol=1e-8,atol=0) and r['mode']==mode];print(eps,mode,'median naive/goal',np.median([r['naive']/r['bound'] for r in rr]))
if __name__=='__main__':main()
