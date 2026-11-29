#!/usr/bin/env python3
"""A15: spectral gap of augmented joint learning versus constraint coverage."""
import argparse,json
from pathlib import Path
import numpy as np


def audit(F,Q,P,delta=1.):
    n,m=P.shape
    C=np.column_stack((F,-P))
    D=np.zeros((n+m,n+m));D[:n,:n]=Q;D+=delta*C.T@C
    M=np.block([[-D,C.T],[-C,np.zeros((n,n))]])
    vals=np.linalg.eigvals(M);rate=-max(vals.real)
    ds=np.linalg.eigvalsh(D);dmin,dmax=ds[0],ds[-1]
    sig2=np.linalg.eigvalsh(C@C.T)[0]
    lower=min(dmin/2,sig2/dmax)
    upper=2*sig2/dmin if sig2<dmin*dmin/4 else None
    assert rate>=lower-1e-10,(rate,lower)
    if upper is not None:assert rate<=upper+1e-10,(rate,upper)
    return dict(rate=float(rate),coverage=float(sig2),dmin=float(dmin),dmax=float(dmax),lower=float(lower),upper=None if upper is None else float(upper))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=Path('a15_results.json'));args=ap.parse_args()
    rows=[];slopes=[];gaps=np.logspace(-1,-5,17)
    for exponent in (0.,.25,.5,.75,1.,2.,None):
        group=[]
        for e in gaps:
            p=.5*e**exponent if exponent is not None else 0.
            F=np.diag([e,1.]);P=np.array([[p],[np.sqrt(1-p*p)]])
            r=audit(F,np.eye(2),P);group.append(dict(epsilon=float(e),overlap=float(p),exponent=exponent,**r))
        rows+=group
        tail=group[-7:];s=float(np.polyfit(np.log([r['epsilon'] for r in tail]),np.log([r['rate'] for r in tail]),1)[0]);expected=2*min(1.,exponent) if exponent is not None else 2.
        assert abs(s-expected)<.06,(exponent,s,expected)
        slopes.append(dict(overlap_exponent=exponent,observed=s,expected=expected,last_rate=group[-1]['rate']))
    rng=np.random.default_rng(150);random=[]
    for i in range(150):
        n=4+i%5;m=1+i%3;U,_=np.linalg.qr(rng.normal(size=(n,n)));V,_=np.linalg.qr(rng.normal(size=(n,n)))
        e=10**rng.uniform(-4,-1);F=(U*np.geomspace(e,1,n))@U.T;Q=(V*np.geomspace(.5,2,n))@V.T
        P,_=np.linalg.qr(rng.normal(size=(n,m)));delta=float(10**rng.uniform(-.5,.5))
        random.append(dict(case=i,n=n,m=m,epsilon=float(e),delta=delta,**audit(F,Q,P,delta)))
    # Exact dark mode: when P is orthogonal to the slow coordinate, the scalar
    # h/lambda block has polynomial s^2+(1+delta*eps^2)s+eps^2.
    for e in (.1,.01,.001):
        expected=2*e*e/(1+e*e+np.sqrt((1+e*e)**2-4*e*e))
        assert abs(audit(np.diag([e,1.]),np.eye(2),np.array([[0.],[1.]]))['rate']-expected)<1e-12
    data=dict(status='A15_TASK_COVERAGE_PASS',checks=len(rows)+len(random)+3,slopes=slopes,rows=rows,random=random,upper_bound_cases=sum(r['upper'] is not None for r in rows+random))
    args.out.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');print(data['status'],data['checks'],'checks');print('upper_bound_cases',data['upper_bound_cases']);print(json.dumps(slopes,indent=2))
if __name__=='__main__':main()
