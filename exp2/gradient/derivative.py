"""Adjoints of the converged SPD QP, valid on a stable independent active set.

The direct path keeps the explicit dependence of x on p. The compact path
eliminates inactive constraints. Neither computes (A.T A)^-1, nor changes x.
All matrices are in the original unscaled coordinates. rho=1 is used only
to express the fixed point. The sign convention is y<0 for lower bounds.
"""
import torch


def _active(z, y, lo, hi):
    lower = y < -1e-9
    upper = y > 1e-9
    active = lower | upper
    slack = torch.minimum(z-lo, hi-z)
    if ((~active) & (slack <= 1e-10)).any().item() or ((hi-lo) <= 1e-10).any().item():
        raise RuntimeError("Weak or two-sided active bound. A unique derivative is not certified.")
    return lower, upper, active


def _direct(g, Q, A, active):
    # F(v)=A X(v)+v-proj(v), X(v)=H^-1[-p+A.T(2proj(v)-v)].
    # (I-F_v)^T t = X_v^T g. d = -H^-1(g+A.T t).
    D = (~active).to(g.dtype)
    R = 2*D-1
    H = Q + A.mT @ A
    L = torch.linalg.cholesky(H)
    both = torch.cholesky_solve(torch.cat([g,A.mT],dim=-1),L)
    h,V = both[:,:,:1],both[:,:,1:]
    M = torch.diag_embed(D.squeeze(-1)) - R*(A@V)
    t = torch.linalg.solve(M,R*(A@h))
    d = -h-V@t
    return d, torch.where(active,t,0.)


def _compact(g, Q, A, active):
    # Q=L L.T, V=L^-1 B.T with B the row-normalized active submatrix.
    # Solve the Schur complement in active space, padding only to max k.
    batch,m,n = A.shape
    mask = active.squeeze(-1)
    k = int(mask.sum(dim=1).max())
    if k > n:
        raise RuntimeError("More active constraints than variables. LICQ fails.")
    L = torch.linalg.cholesky(Q)
    if k == 0:
        return -torch.cholesky_solve(g,L), torch.zeros_like(active,dtype=g.dtype)
    row, col = mask.nonzero(as_tuple=True)
    pos = mask.long().cumsum(dim=1)[row,col]-1
    rows = A[row,col]
    size = torch.linalg.vector_norm(rows,dim=1,keepdim=True)
    if (size == 0).any().item():
        raise RuntimeError("Zero active row")
    B = Q.new_zeros((batch,k,n))
    B[row,pos] = rows/size
    rhs = torch.linalg.solve_triangular(L, torch.cat((g,B.mT),dim=2), upper=False)
    h,V = rhs[:,:,:1], rhs[:,:,1:]
    S = V.mT @ V
    # Identity on dummy coordinates leaves the actual solve unchanged.
    pad = torch.ones((batch,k),dtype=torch.bool,device=Q.device)
    pad[row,pos] = False
    S.diagonal(dim1=-2,dim2=-1).masked_fill_(pad,1.)
    chol,info = torch.linalg.cholesky_ex(S)
    piv = chol.diagonal(dim1=-2,dim2=-1)
    scale = S.diagonal(dim1=-2,dim2=-1)
    if (info != 0).any().item() or (piv.square() <= 1e-12*scale).any().item():
        raise RuntimeError("Dependent or poorly conditioned active rows. LICQ check failed.")
    weights = torch.cholesky_solve(-(V.mT@h),chol)
    d = torch.linalg.solve_triangular(L.mT,-h-V@weights,upper=True)
    w = Q.new_zeros((batch,m,1))
    w[row,col] = weights[row,pos]/size
    return d,w


def adjoint(g,x,z,y,Q,A,lo,hi,mode="compact"):
    lower,upper,active = _active(z,y,lo,hi)
    if mode == "compact":
        d,w = _compact(g,Q,A,active)
    elif mode == "direct":
        d,w = _direct(g,Q,A,active)
    else:
        raise ValueError(mode)
    dQ = .5*(d@x.mT+x@d.mT)
    dA = y@d.mT+w@x.mT
    return dQ,d,dA,torch.where(lower,-w,0.),torch.where(upper,-w,0.)
