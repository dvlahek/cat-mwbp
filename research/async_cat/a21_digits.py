#!/usr/bin/env python3
"""A21: unforced geometry in trained implicit classifiers on sklearn digits."""
import argparse,json
from pathlib import Path
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from scipy.stats import spearmanr

def eq(W,U,x):
    drive=x@U.T; h=np.zeros_like(drive); eye=np.eye(len(W))
    for _ in range(60):
        r=np.arctanh(h)-h@W-drive
        if np.max(abs(r))<1e-12:return h
        J=eye/(1-h*h)[:,:,None]-W
        d=np.linalg.solve(J,r[...,None])[...,0]; old=np.linalg.norm(r,axis=1); a=np.ones(len(h))
        for _ in range(40):
            v=h-a[:,None]*d; safe=np.max(abs(v),axis=1)<1-1e-12
            rr=np.arctanh(np.clip(v,-1+1e-12,1-1e-12))-v@W-drive
            good=safe & (np.linalg.norm(rr,axis=1)<=old+1e-13)
            if np.all(good):break
            a[~good]*=.5
        else:raise RuntimeError('line search')
        h=v
    raise RuntimeError('equilibrium cap')

def soft(z):
    z=z-z.max(axis=1,keepdims=True);p=np.exp(z);return p/p.sum(axis=1,keepdims=True)

def metrics(W,U,R,x,y):
    h=eq(W,U,x);p=soft(h@R.T);return float(-np.log(p[np.arange(len(y)),y]).mean()),float(np.mean(p.argmax(1)==y))

def grads(W,U,R,x,y):
    h=eq(W,U,x);p=soft(h@R.T);p[np.arange(len(y)),y]-=1
    J=np.eye(len(W))/(1-h*h)[:,:,None]-W;lam=np.linalg.solve(J,(p@R)[...,None])[...,0]
    gW=lam.T@h/len(x);gW=(gW+gW.T)/2
    return gW,lam.T@x/len(x),p.T@h/len(x)

def diagnostics(W,U,R,x,y,seed,rho,epoch):
    h=eq(W,U,x); probs=soft(h@R.T); rows=[];Rc=R-R.mean(axis=0);n=len(W)
    for i,(xi,hi,pi) in enumerate(zip(x,h,probs)):
        J=np.diag(1/(1-hi*hi))-W;s,V=np.linalg.eigh(J);v=V[:,0];gap=s[0]
        # P maps symmetric W (Frobenius metric) and encoder U perturbations into drive.
        PP=(xi@xi+.5*(hi@hi))*np.eye(n)+.5*np.outer(hi,hi)
        H=np.linalg.solve(J,Rc.T).T
        gain=np.sqrt(max(0,np.linalg.eigvalsh(H@PP@H.T)[-1]))
        pin=np.sqrt(v@PP@v);out=np.linalg.norm(Rc@v);pole=pin*out/gap
        # softmax cross-entropy GN; same parameter subset, fixed readout
        D=np.diag(pi)-np.outer(pi,pi);d,Q=np.linalg.eigh(D);Dhalf=(Q*np.sqrt(np.maximum(d,0)))@Q.T
        Hg=Dhalf@H;gn=max(0,np.linalg.eigvalsh(Hg@PP@Hg.T)[-1]);gp=pi.copy();gp[y[i]]-=1
        grad=np.sqrt(max(0,(gp@H)@PP@(gp@H)))
        # Compare actual finite nonlinear response to linear derivative on one fixed random direction.
        fd=None
        if i<4:
            rng=np.random.default_rng(9000+i);dW=rng.normal(size=W.shape);dW=(dW+dW.T)/2;dU=rng.normal(size=U.shape);norm=np.sqrt(np.sum(dW*dW)+np.sum(dU*dU));dW/=norm;dU/=norm
            dh=np.linalg.solve(J,dW@hi+dU@xi);pred=Rc@dh;step=min(1e-5,(1-np.linalg.norm(W,2))/10)
            hp=eq(W+step*dW,U+step*dU,xi[None,:])[0];hm=eq(W-step*dW,U-step*dU,xi[None,:])[0]
            fd=float(np.linalg.norm(Rc@(hp-hm)/(2*step)-pred)/max(np.linalg.norm(pred),1e-12))
        rows.append(dict(seed=seed,rho=rho,epoch=epoch,sample=i,gap=float(gap),cond=float(s[-1]/gap),gain=float(gain),pole=float(pole),pin=float(pin),out=float(out),alignment=float(out/(np.linalg.norm(Rc,'fro')/np.sqrt(n))),gn=float(gn),grad=float(grad),gn_pole=float(pin*np.linalg.norm(Dhalf@Rc@v)/gap),fd=fd))
    return rows

def train(x,y,xt,yt,seed,rho,epochs):
    rng=np.random.default_rng(seed);n=16;Q,_=np.linalg.qr(rng.normal(size=(n,n)));W=(Q*np.r_[np.linspace(-.2,.5,n-1),rho])@Q.T
    U=rng.normal(0,.01,(n,x.shape[1]));R=rng.normal(0,.15,(10,n));params=[W,U,R];m=[np.zeros_like(p) for p in params];v=[a.copy() for a in m];t=0;rows=[];history=[]
    for ep in range(epochs+1):
        if ep in (0,1,5,10,20,epochs):
            loss,acc=metrics(*params,xt,yt);history.append(dict(seed=seed,rho=rho,epoch=ep,loss=loss,accuracy=acc,w_norm=float(np.linalg.norm(params[0],2))))
            rows+=diagnostics(*params,xt[:48],yt[:48],seed,rho,ep)
        if ep==epochs:break
        order=rng.permutation(len(x))
        for k in range(0,len(x),128):
            ids=order[k:k+128];gg=grads(*params,x[ids],y[ids]);t+=1
            for j,g in enumerate(gg):
                m[j]=.9*m[j]+.1*g;v[j]=.999*v[j]+.001*g*g;params[j]-=.003*(m[j]/(1-.9**t))/(np.sqrt(v[j]/(1-.999**t))+1e-8)
            vals,V=np.linalg.eigh((params[0]+params[0].T)/2);params[0]=(V*np.clip(vals,-rho,rho))@V.T
    return rows,history

def summary(rows,history,epochs):
    pairs={}
    for r in rows:pairs.setdefault((r['seed'],r['rho'],r['sample']),{})[r['epoch']]=r
    per=[]
    for seed,rho in sorted({(r['seed'],r['rho']) for r in rows}):
        pp=[v for k,v in pairs.items() if k[:2]==(seed,rho)];near=[(v[0],v[epochs]) for v in pp if v[epochs]['gap']<=.5*v[0]['gap']]
        transitions=[]
        for v in pp:
            ep=sorted(v)
            transitions += [(v[a],v[b]) for a,b in zip(ep,ep[1:]) if v[b]['gap']<=.5*v[a]['gap']]
        per.append(dict(seed=seed,rho=rho,initial_final_gap_ratio=float(np.median([v[epochs]['gap']/v[0]['gap'] for v in pp])),initial_final_alignment_ratio=float(np.median([v[epochs]['alignment']/v[0]['alignment'] for v in pp])),initial_final_gain_ratio=float(np.median([v[epochs]['gain']/v[0]['gain'] for v in pp])),near=len(near),protected=sum(b['gain']<=1.2*a['gain'] and b['pin']*b['out']<=1.2*a['pin']*a['out']*b['gap']/a['gap'] for a,b in near),transitions=len(transitions),protected_transitions=sum(b['gain']<=1.2*a['gain'] and b['pin']*b['out']<=1.2*a['pin']*a['out']*b['gap']/a['gap'] for a,b in transitions)))
    # Fixed scalar scores; calibration-free rank comparison on held-out model seeds 211,212.
    test=[r for r in rows if r['seed'] in (211,212)];scores={}
    for target,keys in [('gain',('gap','cond','grad','pole')),('gn',('gap','cond','grad','gn_pole'))]:
        scores[target]={k:float(spearmanr([(-1 if k=='gap' else 1)*np.log(max(r[k],1e-30)) for r in test],[np.log(max(r[target],1e-30)) for r in test]).statistic) for k in keys}
    return per,scores

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=Path('a21_results.json'));ap.add_argument('--epochs',type=int,default=20);args=ap.parse_args()
    x,y=load_digits(return_X_y=True);x=x/16.;x=x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12);x,xt,y,yt=train_test_split(x,y,test_size=.25,stratify=y,random_state=210)
    rows=[];history=[]
    for seed in (210,211,212):
        for rho in (.9,.99,.999):
            r,h=train(x,y,xt,yt,seed,rho,args.epochs);rows+=r;history+=h;print('completed',seed,rho,h[-1],flush=True)
    per,scores=summary(rows,history,args.epochs);out=dict(status='A21_DIGITS_PILOT',epochs=args.epochs,rows=rows,history=history,per_model=per,scores=scores);args.out.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print(json.dumps(dict(per_model=per,scores=scores,max_fd=max(r['fd'] for r in rows if r['fd'] is not None)),indent=2))
if __name__=='__main__':main()
