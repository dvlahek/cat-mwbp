"""A19: exact coarse adjoint elimination and matched CAT/Cheb/CG controls."""
import argparse,json,time
from pathlib import Path
import numpy as np


def dot(x,y):return float(x@y)
def proj(x):return x-x.mean()


def case(n,eps,kind,seed,source):
    rng=np.random.default_rng(seed);rho=1-eps;mix=.5 if kind=='mixed' else 0.
    def W(x):return rho*((1-mix)*.5*(np.roll(x,1)+np.roll(x,-1))+mix*x.mean())
    h=np.sqrt(eps)*rng.uniform(-.5,.5,n);d=1/(1-h*h);w=np.ones(n)/np.sqrt(n)
    # h is an exact equilibrium of the constructed drive at the chosen weights.
    drive=np.arctanh(h)-W(h)
    target=h-rng.normal(size=n)/np.sqrt(n);g=h-target
    if source=='transverse':g=proj(g)
    J=lambda x:d*x-W(x)
    A=np.column_stack([J(e) for e in np.eye(n)]);exact=np.linalg.solve(A,g)
    mu=1-rho*(1-mix)*np.cos(2*np.pi/n);L=float(d.max()+rho)
    a=float(np.mean((d-1)+eps));b=proj(d)/np.sqrt(n);g0=dot(w,g)
    assert np.linalg.norm(J(w)-a*w-b)<1e-12
    # Actual derivatives for recurrent scale, input gain, shared bias.
    G=np.stack([W(h)/rho,drive,w]);
    S=A-np.outer(b,b)/a
    V=np.linalg.qr(np.column_stack([w,np.eye(n)[:,:n-1]]))[0][:,1:]
    vals=np.linalg.eigvalsh(V.T@S@V)
    assert vals[0]>=mu-1e-12 and vals[-1]<=L+1e-12
    return J,g,exact,G,w,a,b,g0,mu,L,float(eps+np.min(d-1)),float(vals[0]),float(vals[-1])


def solve(c,method,tol=1e-6,cap=2000):
    J,g,exact,G,w,a,b,g0,mu,L,low,*_=c; coarse=method.startswith('coarse-');base=method.split('-')[-1]
    start=time.perf_counter();products=0;coarse_dots=0;solver_dots=0;checks=0
    def apply(x):
        nonlocal products,coarse_dots
        products+=1;y=J(x)
        if coarse:
            coarse_dots+=2;y=proj(y)-b*(dot(b,x)/a)
        return y
    def recover(z):
        nonlocal coarse_dots
        if coarse:
            coarse_dots+=1;return z+w*((g0-dot(b,z))/a)
        return z
    def cert(r,x):
        nonlocal checks
        checks+=1;r0=dot(w,r);rp=proj(r);ev=np.linalg.norm(rp-b*(r0/a))/mu
        E=min(np.linalg.norm(r)/low,abs(r0)/a+np.sqrt(1+dot(b,b)/a**2)*ev)
        nx=np.linalg.norm(x);return E/(nx-E) if nx>E else float('inf')
    f=proj(g)-b*g0/a if coarse else g.copy();x=np.zeros_like(g);r=f.copy();v=x.copy();p=r.copy();rr=dot(r,r)
    if base=='CG':solver_dots+=1
    l=mu if coarse else low;q=(np.sqrt(L)-np.sqrt(l))/(np.sqrt(L)+np.sqrt(l));alpha=4/(np.sqrt(L)+np.sqrt(l))**2;beta=q*q
    center=(L+l)/2;half=(L-l)/2;prev=1/center;converged=False
    for k in range(cap+1):
        # Recompute full residual at fixed checkpoints for all methods; charge it.
        if k%5==0 or k==cap:
            lam=recover(x);products+=1;true_r=g-J(lam);bound=cert(true_r,lam)
            if bound<=tol:converged=True;break
        if k==cap:break
        if base=='CG':
            Ap=apply(p);den=dot(p,Ap);solver_dots+=1
            if den<=1e-300 or rr<=1e-300:break
            step=rr/den;x+=step*p;r-=step*Ap;newrr=dot(r,r);solver_dots+=1;p=r+(newrr/rr)*p;rr=newrr
        else:
            if base=='CAT':aa,m=alpha,beta
            elif k==0:aa,m=1/center,0.
            else:
                ff=half*half/(2 if k==1 else 4);aa=1/(center-ff*prev);m=ff*prev*aa
            prev=aa;v=aa*r+m*v;x+=v;r-=apply(v)
    lam=recover(x);products+=1;bound=cert(g-J(lam),lam);converged=bound<=tol
    actual=np.linalg.norm(lam-exact)/np.linalg.norm(exact);grad=np.linalg.norm(G@(lam-exact))/max(np.linalg.norm(G@exact),1e-30)
    # Allow reference rounding near criticality.
    assert actual<=bound+2e-8 or not np.isfinite(bound),(method,actual,bound)
    return dict(method=method,iterations=k,products=products,coarse_dots=coarse_dots,solver_dots=solver_dots,checks=checks,cert=float(bound) if np.isfinite(bound) else None,relative_error=float(actual),gradient_error=float(grad),converged=bool(converged),seconds=time.perf_counter()-start)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=Path('a19_results.json'));args=ap.parse_args();rows=[]
    for n in (24,64):
        for eps in (.1,.001,1e-5,1e-7):
            for kind in ('ring','mixed'):
                for seed in (190,191):
                    for source in ('mixed','transverse'):
                        c=case(n,eps,kind,seed,source)
                        for m in ('CAT','Cheb','CG','coarse-CAT','coarse-Cheb','coarse-CG'):
                            rows.append(dict(n=n,epsilon=eps,kind=kind,seed=seed,source=source,mu=c[8],reduced_min=c[-2],reduced_max=c[-1],**solve(c,m)))
    out=dict(status='A19_ADJOINT_EXECUTED',rows=rows);args.out.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print('runs',len(rows),'certified',sum(r['converged'] for r in rows))
    for eps in (.1,.001,1e-5,1e-7):
        for m in ('CAT','Cheb','CG','coarse-CAT','coarse-Cheb','coarse-CG'):
            g=[r for r in rows if r['epsilon']==eps and r['method']==m];print(eps,m,sum(r['converged'] for r in g),'/',len(g),'median products',np.median([r['products'] for r in g]))
if __name__=='__main__':main()
