"""A18: shared parameter obstruction and critical-mode state correction."""
import argparse,json,time
from pathlib import Path
import numpy as np


def reference(W,d):
    h=np.zeros_like(d)
    for _ in range(60):
        r=np.arctanh(h)-h@W-d
        if np.max(abs(r))<3e-15:return h
        J=np.eye(len(W))[None,:,:]/(1-h*h)[:,:,None]-W
        p=np.linalg.solve(J,r[...,None])[...,0];a=1.
        while np.max(abs(h-a*p))>=.99 or np.linalg.norm(np.arctanh(h-a*p)-(h-a*p)@W-d)>np.linalg.norm(r):
            a*=.5
            if a<1e-10:raise RuntimeError('reference line search')
        h-=a*p
    raise RuntimeError('reference convergence')


def coarse(v,d,rho):
    lo=-1+1e-12-v.min(axis=1);hi=1-1e-12-v.max(axis=1);mean=d.mean(axis=1)
    t=np.clip(np.zeros(len(v)),lo,hi);eps=1-rho
    for k in range(80):
        h=v+t[:,None];f=(np.arctanh(h)-h).mean(axis=1)+eps*t+v.mean(axis=1)-mean
        done=abs(f)<=2e-16
        if np.all(done):return h,k+1
        hi=np.where((f>0)&~done,t,hi);lo=np.where((f<0)&~done,t,lo)
        der=eps+(h*h/(1-h*h)).mean(axis=1);new=t-f/der
        t=np.where(done,t,np.where((new>lo)&(new<hi),new,(lo+hi)/2))
    raise RuntimeError('scalar correction')


def solve(W,d,rho,method,exact,cap=3000,tol=1e-6):
    h=np.zeros_like(d);scalar=0;hist=[];rhist=[];start=time.perf_counter();eps=1-rho;n=len(W);mu=np.linalg.eigvalsh(np.eye(n)-W)[1]
    for k in range(cap):
        if method.startswith('coarse'):
            h,s=coarse(h-h.mean(axis=1,keepdims=True),d,rho);scalar+=s
        Wh=h@W;c=np.arctanh(h)-Wh-d;mean=c.mean(axis=1,keepdims=True);cp=c-mean
        E=min(np.linalg.norm(c)/eps,np.sqrt(n)*np.linalg.norm(cp)/mu+np.sqrt(n)*np.linalg.norm(mean)/eps)
        hn=np.linalg.norm(h);cert=E/(hn-E) if hn>E else float('inf')
        if cert<=tol or k==cap-1:break
        if method.startswith('coarse'):
            base=h-h.mean(axis=1,keepdims=True);r=-.8*cp;g=base+r
            if method=='coarse':h=g;continue
        else:
            g=np.tanh(Wh+d);r=g-h
            if method=='picard':h=g;continue
        hist.append(g.copy());rhist.append(r.copy());hist=hist[-6:];rhist=rhist[-6:]
        R=np.stack(rhist,axis=2);G=np.stack(hist,axis=2);K=np.einsum('bni,bnj->bij',R,R);m=K.shape[1]
        reg=1e-12*np.maximum(np.trace(K,axis1=1,axis2=2),1e-30);K+=reg[:,None,None]*np.eye(m)
        z=np.linalg.solve(K,np.ones((len(d),m,1)))[...,0];z/=z.sum(axis=1,keepdims=True)
        cand=np.einsum('bni,bi->bn',G,z);safe=(np.max(abs(cand),axis=1)<.45)&(np.linalg.norm(z,axis=1)<1e5);h=np.where(safe[:,None],cand,g)
    err=np.linalg.norm(h-exact)/np.linalg.norm(exact);assert err<=(E+np.linalg.norm(np.arctanh(exact)-exact@W-d)/eps)/np.linalg.norm(exact)+1e-8
    return h,dict(method=method,actions=k+1,scalar_evals=scalar,relative_error=float(err),certificate=float(cert) if np.isfinite(cert) else None,converged=bool(cert<=tol),seconds=time.perf_counter()-start)


def data(n,eps,seed,kind):
    rng=np.random.default_rng(seed);S=np.zeros((n,n));i=np.arange(n);S[i,(i-1)%n]=S[i,(i+1)%n]=.5
    if kind=='mixed':S=.5*S+.5*np.ones((n,n))/n
    W=(1-eps)*S;phi=rng.normal(size=(8,3));phi[:,0]=1.;u=rng.normal(size=(8,n));u-=u.mean(axis=1,keepdims=True);u*=.02*np.sqrt(eps);u+=eps**1.5*rng.normal(0,.1,(8,1));return W,phi,u


def rank_gate():
    rows=[]
    for eps in (.1,.01,.001,.0001,.00001):
        n=12;w=np.ones(n)/np.sqrt(n);W=(1-eps)*np.outer(w,w);rng=np.random.default_rng(180);Phi=rng.normal(size=(8,3));U,_,_=np.linalg.svd(Phi,full_matrices=True);z=U[:,3];d=eps**1.5*z[:,None]*w
        theta=np.linalg.lstsq(Phi,d@w,rcond=None)[0];r=d-(Phi@theta)[:,None]*w;assert np.linalg.norm(Phi.T@(r@w))<1e-12
        exact=reference(W,d);h,_=coarse(np.zeros_like(d),d,1-eps);amp=np.linalg.norm(exact)/np.linalg.norm(r)
        assert amp*eps>.8 and np.linalg.norm(h-exact)<1e-8
        rows.append(dict(epsilon=eps,amplification=float(amp),scaled=float(eps*amp),rank=int(np.linalg.matrix_rank(Phi))))
    return rows


def train(W,phi,u,eps,method,steps=20):
    teacher=np.array([.2,-.15,.1]);target=reference(W,u+eps**1.5*(phi@teacher)[:,None]);q=np.zeros(3);cost=scalar=0;elapsed=0.;failed=0
    for _ in range(steps):
        d=u[:6]+eps**1.5*(phi[:6]@q)[:,None];exact=reference(W,d)
        h,r=solve(W,d,1-eps,method,exact);cost+=r['actions'];scalar+=r['scalar_evals'];elapsed+=r['seconds'];failed+=not r['converged']
        if not r['converged']:break
        J=np.eye(len(W))[None,:,:]/(1-h*h)[:,:,None]-W;lam=np.linalg.solve(J,(h-target[:6])[...,None])[...,0];grad=eps**.5*phi[:6].T@lam.sum(axis=1)/h.size;q-=.5*grad
    pred=reference(W,u+eps**1.5*(phi@q)[:,None]);loss=np.mean((pred-target)**2,axis=1)/eps
    return dict(method=method,actions=cost,scalar_evals=scalar,forward_seconds=elapsed,failed=int(failed),train_loss=float(loss[:6].mean()),validation_loss=float(loss[6:].mean()),q=q.tolist())


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=Path('a18_results.json'));args=p.parse_args();rows=[];training=[]
    for eps in (.1,.001,.00001):
        for kind in ('ring','mixed'):
            for seed in (181,182,183):
                W,phi,u=data(12,eps,seed,kind);d=u+eps**1.5*(phi@np.array([.3,-.2,.1]))[:,None];exact=reference(W,d)
                for m in ('picard','anderson','coarse','coarse-anderson'):
                    h,r=solve(W,d,1-eps,m,exact);rows.append(dict(epsilon=eps,kind=kind,seed=seed,**r))
                if seed==183:
                    for m in ('anderson','coarse','coarse-anderson'):training.append(dict(epsilon=eps,kind=kind,seed=seed,**train(W,phi,u,eps,m)))
    rank=rank_gate();out=dict(status='A18_SHARED_PILOT',rank=rank,rows=rows,training=training)
    args.out.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print('forward',len(rows),'training',len(training),'rank',len(rank))
    for e in (.1,.001,.00001):
        for m in ('picard','anderson','coarse','coarse-anderson'):
            rr=[r for r in rows if r['epsilon']==e and r['method']==m];print(e,m,sum(r['converged'] for r in rr),np.median([r['actions'] for r in rr]),np.median([r['seconds'] for r in rr]),np.median([r['scalar_evals'] for r in rr]))
    print('training',json.dumps(training));print('rank',rank)
if __name__=='__main__':main()
