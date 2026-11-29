#!/usr/bin/env python3
"""A16: rank-limited coverage and deployed-equilibrium observability."""
import argparse,json
from pathlib import Path
import numpy as np


def rank_gate():
    rng=np.random.default_rng(160); rows=[]; worst=0.
    for n in (4,8,16):
        for eps in (.001,.03,.1):
            for dark in (1,2,3):
                if dark>=n:continue
                eig=np.r_[np.full(dark,eps),np.linspace(.4,1,n-dark)]
                U,_=np.linalg.qr(rng.normal(size=(n,n))); F=(U*eig)@U.T; A=F@F
                for m in range(1,min(n,5)):
                    for g in (.2,1.):
                        cap=min(eig[0]**2+g*g,eig[m]**2)
                        optimal=g*U[:,:m]; actual=float(np.linalg.eigvalsh(A+optimal@optimal.T)[0])
                        worst=max(worst,abs(cap-actual));assert abs(cap-actual)<1e-12
                        random=[]
                        for _ in range(12):
                            V,_=np.linalg.qr(rng.normal(size=(n,m))); P=g*V
                            val=float(np.linalg.eigvalsh(A+P@P.T)[0]);assert val<=cap+1e-12
                            random.append(val)
                            # Invertible reparametrization, norm budget unchanged.
                            S=np.diag(rng.uniform(.2,1.,m)); PS=P@S
                            assert np.linalg.eigvalsh(A+PS@PS.T)[0]<=val+1e-12
                        rows.append(dict(n=n,epsilon=eps,dark=dark,rank=m,gain=g,cap=float(cap),optimal=actual,random_median=float(np.median(random))))
    return rows,worst


def trajectory(eps,p,target,step=.2,steps=6000,tol=1e-5):
    F=np.diag([eps,1.]); P=np.array([[p],[np.sqrt(1-p*p)]]); C=np.column_stack((F,-P))
    Q=np.eye(2); D=np.diag([1.,1.,0.])+C.T@C
    # Use the A14 semi-implicit update with K=D and coupling C.T.
    U=np.eye(3)-step*D; M=np.block([[U,step*C.T],[-step*C@U,np.eye(2)-step**2*C@C.T]])
    margin=float(np.linalg.eigvalsh(2*step*D+step**2*C.T@C)[-1]);assert margin<4
    H=np.linalg.solve(F,P); y=H[:,0]/np.linalg.norm(H) if target=='representable' else np.ones(2)/np.sqrt(2)
    ts=np.linalg.lstsq(H,y,rcond=None)[0]; hs=H@ts; ls=np.linalg.solve(F.T,hs-y); star=np.r_[hs,ts,ls]
    # Absolute errors scaled by unit target norm; measure excess loss through
    # ||H(theta-theta*)||, not by subtracting nearly equal losses.
    e=-star.copy(); hist=np.empty((steps+1,4)); max_identity=0.
    for k in range(steps+1):
        h=e[:2]+hs; theta=e[2:3]+ts; c=F@h-P@theta; deployed=H@theta
        hist[k]=[np.linalg.norm(e),np.linalg.norm(h-hs),np.linalg.norm(deployed-hs),np.linalg.norm(c)]
        max_identity=max(max_identity,np.linalg.norm(deployed-h+np.linalg.solve(F,c)))
        e=M@e
    assert max_identity<1e-9
    def settle(a):
        bad=np.flatnonzero(a>tol)
        return 0 if len(bad)==0 else int(bad[-1]+1) if bad[-1]<steps else None
    return dict(epsilon=eps,overlap=p,target=target,discrete_rate=float(-np.log(max(abs(np.linalg.eigvals(M))))),margin=margin,full_settle=settle(hist[:,0]),state_settle=settle(hist[:,1]),deployed_settle=settle(hist[:,2]),raw_feasibility_settle=settle(hist[:,3]),peak_deployed_error=float(max(hist[:,2])),final_errors=hist[-1].tolist(),identity_error=float(max_identity))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=Path('a16_results.json'));args=ap.parse_args()
    rows,err=rank_gate(); traj=[trajectory(e,p,t) for e in (1e-1,1e-2,1e-3,1e-4,1e-5,1e-6) for p in (0.,.5,1.) for t in ('representable','mixed')]
    data=dict(status='A16_COVERAGE_OBSERVABILITY_PASS',rank_cases=len(rows),random_checks=12*len(rows),max_rank_error=err,trajectory_cases=len(traj),rank=rows,trajectories=traj)
    args.out.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');print(data['status'],data['rank_cases'],data['random_checks'],data['trajectory_cases']);print('max_rank_error',err)
    for r in traj:
        if r['target']=='mixed':print(r['epsilon'],r['overlap'],r['discrete_rate'],r['full_settle'],r['deployed_settle'],r['peak_deployed_error'])
if __name__=='__main__':main()
