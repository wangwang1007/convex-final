"""KKT polishing for the strictly convex box QPs of Experiment 1, without AA."""
from common import *

def norm(x):
    return x.abs().amax(dim=1,keepdim=True)

def residual(Q,p,x,l,h):
    g=Q@x+p
    return norm(x-torch.clamp(x-g,min=l,max=h))

@torch.no_grad()
def polish(Q,p,l,h,x,z,y,max_rounds=5):
    """PDAS correction, independently accepted or reverted for each batch member.
    Use the same sign convention as SCQPTH: Qx+p+y=0.
    Requires SPD Q and finite strictly ordered bounds. No reference solution used.
    """
    X,Z,Y=x.clone(),z.clone(),y.clone()
    before=residual(Q,p,x,l,h)
    status=[]
    for j in range(len(Q)):
        q,b,lo,hi=Q[j],p[j],l[j],h[j]
        # Exact projection in the final ADMM step normally gives this initial mask.
        lower=(y[j]<0)&(z[j]<=lo+1.e-12)
        upper=(y[j]>0)&(z[j]>=hi-1.e-12)
        reason='round_limit'
        for count in range(1,max_rounds+1):
            free=~(lower|upper)
            a=torch.where(lower,lo,torch.where(upper,hi,0.))
            idx=free.flatten().nonzero().flatten()
            if idx.numel():
                H=q.index_select(0,idx).index_select(1,idx)
                chol,info=torch.linalg.cholesky_ex(H)
                if info.item():
                    reason='factorization'
                    break
                a[idx]=torch.cholesky_solve(-(b+q@a)[idx],chol)
            g=q@a+b
            if not torch.isfinite(g).all().item():
                reason='nonfinite'
                break
            # Wrong multiplier signs release bounds. Offending free variables join bounds.
            newlo=(lower & (g>=0)) | (free & (a<lo))
            newhi=(upper & (g<=0)) | (free & (a>hi))
            if torch.equal(newlo,lower) and torch.equal(newhi,upper):
                candidate_y=torch.where(free,0.,-g)
                station=(g+candidate_y).abs().max()
                pg=(a-torch.clamp(a-g,min=lo,max=hi)).abs().max()
                if station<=1.e-9 and pg<=1.e-9 and pg<=before[j].item():
                    X[j],Z[j],Y[j]=a,a,candidate_y
                    reason='accepted'
                else:
                    reason='residual'
                break
            lower,upper=newlo,newhi
        status.append((reason,count))
    return X,Z,Y,status

def original_backward(Q,p,A,l,h,x,z,y):
    # Same all-ones upstream gradient and same eps as scqpth_control().
    out=scqpth_grad(torch.ones_like(x),x,z,y,Q,A,l,h,eps=1e-6)
    return out[:2]

class KKTBox(torch.autograd.Function):
    """Differentiable box layer for training Q,p only, just as in the benchmark."""
    @staticmethod
    def forward(ctx,Q,p,l,h,eps):
        if l.requires_grad or h.requires_grad:
            raise ValueError('Only Q and p gradients supported')
        A=torch.eye(Q.shape[1],dtype=Q.dtype).expand_as(Q).contiguous()
        s=scqpth_solve(Q,p,A,l,h,scqpth_control(eps_abs=eps,eps_rel=eps))
        x,z,y,_=polish(Q,p,l,h,s['x'],s['z'],s['y'])
        ctx.save_for_backward(x,z,y,Q,A,l,h)
        return x
    @staticmethod
    def backward(ctx,dout):
        x,z,y,Q,A,l,h=ctx.saved_tensors
        dq,dp,*_=scqpth_grad(dout.contiguous(),x,z,y,Q,A,l,h,eps=1e-6)
        return dq,dp,None,None,None
