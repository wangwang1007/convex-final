"""Freeze the forward state and compare VJPs against an independent null-space solve.
No iterative tracking, cache of reference answers or timing of the oracle.
"""

if __name__ == "__main__" and not __package__:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from exp2.common import ROOT, torch, np, data, save_rows
from exp2.gradient.reference import oracle
from exp2.adaptive.solver import solve, scqpth_grad
from exp2.gradient.derivative import adjoint
from scipy import linalg
from time import perf_counter
import argparse

D = ROOT/"gradient"
methods = ("original","direct","compact")


def reference_vjp(Q,A,lo,hi,x,y,g):
    active = np.abs(y[:,0])>1e-6
    slack = np.minimum(A@x-lo,hi-A@x)[:,0]
    B = A[active]
    if (slack[~active] < 1e-7).any() or (len(B) and np.linalg.matrix_rank(B)!=len(B)):
        return None
    Z = linalg.null_space(B) if len(B) else np.eye(len(Q))
    dp = -Z@linalg.solve(Z.T@Q@Z,Z.T@g,assume_a="pos") if Z.shape[1] else np.zeros_like(g)
    w = np.zeros_like(y)
    if len(B):
        w[active] = linalg.lstsq(B.T,-g-Q@dp)[0]
    err = max(abs(Q@dp+A.T@w+g).max(), np.abs(B@dp).max(initial=0))
    if err>1e-7:
        raise ValueError("Reference adjoint fails stationarity")
    return ((dp@x.T+x@dp.T)*.5,dp,y@dp.T+w@x.T,
            np.where(y<-1e-6,-w,0),np.where(y>1e-6,-w,0))


def evaluate(method,g,state):
    if method=="original":
        return scqpth_grad(g,*state)[:5]
    return adjoint(g,*state,mode=method)


def measure(n,m,seed,exp,random_loss=False):
    args=data(n,m,seed,requires_grad=False)[:5]
    Q,p,A,lo,hi=args
    x,z,y,info=solve(*args,10.**-exp,group="G3",threshold=2.,rescale=True)
    assert info["converged"]==len(x) and not info["infeasible"]
    g=torch.ones_like(p)
    if random_loss:
        g=torch.randn(p.shape,dtype=p.dtype,generator=torch.Generator().manual_seed(717+seed))
    state=(x,z,y,Q,A,lo,hi)
    reference,valid,ys,xs,residual=[],[],[],[],[]
    for i in range(len(x)):
        q,b,a,l,h=[v[i].numpy() for v in args]
        xx,yy,err=oracle(q,b,a,l,h)
        grad=reference_vjp(q,a,l,h,xx,yy,g[i].numpy())
        xs.append(xx)
        ys.append(yy)
        residual.append(err)
        valid.append(grad is not None)
        if grad is None:
            grad=tuple(np.zeros_like(u) for u in (q,b,a,l,h))
        reference.append(grad)
    valid=np.array(valid)
    truth=list(map(np.stack,zip(*reference)))
    rank=np.linalg.matrix_rank(A.numpy())
    zero=(A.numpy()==0).all(axis=1).sum(axis=1)
    active=(y.abs().numpy()>1e-9)[:,:,0]
    real=(np.abs(ys)>1e-6)[:,:,0]
    match=((np.sign(y.numpy()[:,:,0])*active)==(np.sign(np.stack(ys)[:,:,0])*real)).all(axis=1)
    base=dict(n=n,m=m,seed=seed,exp=exp,loss="random" if random_loss else "ones")
    # 3 balanced rotations, before any comparison to the reference.
    for name in methods:
        evaluate(name,g,state)
    values,timing={},[]
    for rep in range(3):
        for order in range(3):
            name=methods[(rep+seed+order)%3]
            start=perf_counter()
            result=evaluate(name,g,state)
            elapsed=perf_counter()-start
            timing.append(dict(**base,rep=rep,order=order,method=name,seconds=elapsed))
            values[name]=result
    for aa,bb in zip(values["direct"],values["compact"]):
        torch.testing.assert_close(aa,bb,atol=3e-7,rtol=1e-6)
    xref=torch.from_numpy(np.stack(xs))
    yref=torch.from_numpy(np.stack(ys))
    zref=A@xref
    rows=[]
    for name in methods:
        exact_dp=evaluate(name,g,(xref,zref,yref,Q,A,lo,hi))[1].numpy() if valid.all() else None
        for i in range(len(x)):
            row=dict(**base,index=i,method=name,rank=rank[i],zero_cols=zero[i],
                     active=int(real[i].sum()),match=int(match[i]),valid=int(valid[i]),
                     kkt=residual[i],x_abs=np.linalg.norm(x[i].numpy()-xs[i]),
                     x_norm=np.linalg.norm(xs[i]),oracle_dp_abs="")
            if valid[i] and exact_dp is not None:
                row["oracle_dp_abs"]=np.linalg.norm(exact_dp[i]-truth[1][i])
            for col,v,ref in zip(["dQ","dp","dA","dl","du"],values[name],truth):
                row[col+"_abs"]=np.linalg.norm(v[i].numpy()-ref[i]) if valid[i] else ""
                row[col+"_norm"]=np.linalg.norm(ref[i]) if valid[i] else ""
            rows.append(row)
    return rows,timing


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--large",action="store_true")
    opt=p.parse_args()
    jobs=[(25,25,s,5,False) for s in range(20,25)]
    jobs.extend((n,m,s,5,False) for n in (25,50,100) for m in (n,2*n) for s in range(30,35))
    jobs.extend((25,m,s,5,True) for m in (25,50) for s in range(30,35))
    if opt.large:
        jobs.extend((250,m,s,5,False) for m in (250,500) for s in (30,31,32))
    rows,times=[],[]
    for job in jobs:
        records,timing=measure(*job)
        rows.extend(records)
        times.extend(timing)
        print(job,len(rows),flush=True)
        if (len(rows)//96)%5==0 or job==jobs[-1]:
            save_rows(D/"rank_cases.csv",rows)
            save_rows(D/"rank_timing.csv",times)


if __name__=="__main__":
    main()
