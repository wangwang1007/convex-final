"""Optional general-constraint layer: validate a proposed face before using its VJP.

Two RHSs share a Q Cholesky and a padded active Schur factor. A rejected
face gets one tighter ADMM solve. Never use OSQP, rank labels or test data
in this layer. Double precision, finite bounds and SPD Q are required.
"""
from exp2.common import torch
from exp2.adaptive.solver import solve


class UnstableFace(RuntimeError):
    pass


def factor(Q,A,mask):
    L=torch.linalg.cholesky(Q)
    batch,m,n=A.shape
    k=max(1,int(mask.sum(dim=1).max()))
    if k>n:
        raise UnstableFace("Too many active rows")
    row,col=mask.nonzero(as_tuple=True)
    pos=mask.long().cumsum(dim=1)[row,col]-1
    values=A[row,col]
    norms=torch.linalg.vector_norm(values,dim=1,keepdim=True)
    if (norms<=0).any().item():
        raise UnstableFace("Zero active row")
    C=Q.new_zeros((batch,k,n))
    C[row,pos]=values/norms
    V=torch.linalg.solve_triangular(L,C.mT,upper=False)
    S=V.mT@V
    pad=torch.ones((batch,k),dtype=torch.bool,device=Q.device)
    pad[row,pos]=False
    S.diagonal(dim1=-2,dim2=-1).masked_fill_(pad,1.)
    R,info=torch.linalg.cholesky_ex(S)
    piv=R.diagonal(dim1=-2,dim2=-1)
    if (info!=0).any().item() or (piv.square()<=1e-12*S.diagonal(dim1=-2,dim2=-1)).any().item():
        raise UnstableFace("The proposed active rows are dependent or ill conditioned")
    return L,V,R,row,col,pos,norms


def action(factors,g,bounds,primal):
    L,V,R,row,col,pos,norms=factors
    h=torch.linalg.solve_triangular(L,g,upper=False)
    rhs=-(V.mT@h)
    if primal:
        rhs[row,pos]-=bounds[row,col]/norms
    u=torch.cholesky_solve(rhs,R)
    x=torch.linalg.solve_triangular(L.mT,-h-V@u,upper=True)
    y=torch.zeros_like(bounds)
    y[row,col]=u[row,pos]/norms
    return x,y


def maximum(a):
    return a.abs().amax(dim=(1,2))


def certify(Q,p,A,lo,hi,y):
    low=y < -1e-9
    high=y > 1e-9
    mask=(low|high).squeeze(-1)
    factors=factor(Q,A,mask)
    b=torch.where(low,lo,hi)
    x,w=action(factors,p,b,True)
    ax=A@x
    slack=torch.minimum(ax-lo,hi-ax)
    scale=1.+torch.maximum(lo.abs(),hi.abs())
    margin=torch.where(low,-w,torch.where(high,w,slack/scale))
    consistent=(margin>1e-9).all(dim=2).all(dim=1)
    station=maximum(Q@x+p+A.mT@w)/(1.+maximum(p)+maximum(Q@x)+maximum(A.mT@w))
    normal=maximum((ax-torch.maximum(lo,torch.minimum(ax+w,hi)))/scale)
    err=torch.maximum(station,normal)
    ok=consistent & (err<=1e-9) & torch.isfinite(err)
    return x,w,factors,ok,err


class _Verified(torch.autograd.Function):
    @staticmethod
    def forward(ctx,Q,p,A,lo,hi,tol,stats,group):
        stats.clear()
        # Separate derivatives for the lower and upper bounds require an open
        # interval. An equality may have a signed multiplier and still fail this.
        if not (torch.isfinite(lo) & torch.isfinite(hi) & (hi-lo > 1e-10)).all().item():
            raise UnstableFace("Bounds must be finite and separated by more than 1e-10.")
        args=(Q,p,A,lo,hi)
        kwargs=dict(group=group,threshold=2.,rescale=True)
        _,_,y,info=solve(*args,tol,**kwargs)
        stats.update(initial_steps=info["steps"],retry_steps=0,retried=0)
        try:
            x,w,fac,ok,err=certify(*args,y)
        except UnstableFace:
            # No factor available, retry the whole batch.
            ok=torch.zeros(len(p),dtype=torch.bool,device=p.device)
        if not ok.all().item():
            bad=~ok
            stats["retried"]=int(bad.sum())
            _,_,yy,extra=solve(*(v[bad] for v in args),min(1e-10,tol/100),**kwargs)
            stats["retry_steps"]=extra["steps"]
            y=y.clone()
            y[bad]=yy
            x,w,fac,ok,err=certify(*args,y)
            if not ok.all().item():
                raise UnstableFace("A stable optimal face could not be verified after retry.")
        stats.update(max_residual=err.max().item(),certified=int(ok.sum()))
        ctx.save_for_backward(x,w,*fac)
        return x

    @staticmethod
    def backward(ctx,g):
        x,y,*fac=ctx.saved_tensors
        d,w=action(fac,g,y,False)
        return (.5*(d@x.mT+x@d.mT),d,y@d.mT+w@x.mT,
                torch.where(y<0,-w,0.),torch.where(y>0,-w,0.),None,None,None)


class VerifiedQP(torch.nn.Module):
    """On a rejected or ambiguous face, fail explicitly after one retry."""
    def __init__(self,tol=1e-3,group="G3"):
        super().__init__()
        if group not in ("G0","G3"):
            raise ValueError(group)
        self.group=group
        self.tol=tol
        self.stats={}

    def forward(self,Q,p,A,lo,hi):
        return _Verified.apply(Q,p,A,lo,hi,self.tol,self.stats,self.group)
