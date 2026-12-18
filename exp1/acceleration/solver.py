"""Box-constrained SCQPTH forward variants for Experiment 1 (batched float64 CPU)."""
import os,sys
from pathlib import Path
for var in ("MKL_NUM_THREADS","OMP_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[var]="4"
os.environ["MPLBACKEND"]="Agg"
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/"vendor"/d) for d in ("scqpth","scqpth_bench")]
import torch
from scqpth.scqpth import scqpth_solve,scqpth_grad
from scqpth.control import scqpth_control
from experiments.utils import create_box_qp_data

def data(n,mode,seed,batch=32):
    Q,p,A,l,h,*_=create_box_qp_data(n,batch,0.5,seed=seed)
    if mode=="paper": l,h=l*n,h*n
    return Q,p,A,l,h

def norm(v):
    return v.abs().amax(1,keepdim=True)

def check(x,z,y,qx,p):
    r=norm(x-z)/(1+torch.maximum(norm(x),norm(z)))
    d=norm(qx+p+y)/(1+torch.maximum(norm(p),torch.maximum(norm(qx),norm(y))))
    return torch.maximum(r,d)

@torch.no_grad()
def baseline(Q,p,A,l,h,tol):
    s=scqpth_solve(Q,p,A,l,h,scqpth_control(eps_abs=tol,eps_rel=tol))
    return s["x"],s["z"],s["y"],s["iter"]+1

@torch.no_grad()
def box(Q,p,A,l,h,tol,alpha=1.5,factor=1.,power=0.9,limit=10000,interval=25):
    # Same diagonal equilibration as SCQPTH when A=I
    n=Q.size(1)
    D=Q.abs().amax(dim=1).rsqrt()
    a,b=torch.quantile(D,torch.tensor([.1,.9],dtype=D.dtype),dim=1)
    w=(a/b)[:,None]
    D=(w*D+(1-w)*D.mean(1,keepdim=True)).unsqueeze(-1)
    B=D*Q*D.mT
    c=D*p
    lo,hi=l/D,h/D
    size=torch.linalg.matrix_norm(B,keepdim=True)/(n**.5)
    scale=(c.square().mean(1,keepdim=True).sqrt()/((hi-lo)*.5).mean(1,keepdim=True))/size
    rho=(factor*size*scale.pow(power)).clamp(1e-6,1e6)
    M=B.clone()
    M.diagonal(dim1=1,dim2=2).add_(rho[:,:,0])
    L=torch.linalg.cholesky(M)
    # Precompute the affine ADMM step once for the fixed penalty.
    P=torch.cholesky_solve(torch.diag_embed(rho[:,:,0].expand(-1,n)),L)
    bias=torch.cholesky_solve(-c,L)
    z=torch.zeros_like(c)
    u=torch.zeros_like(c)
    for i in range(limit):
        x=torch.baddbmm(bias,P,z-u)
        v=alpha*x+(1-alpha)*z+u
        z=torch.clamp(v,min=lo,max=hi)
        u=v-z
        if i%interval==0 or i==limit-1:
            X,Z,Y=D*x,D*z,rho*u/D
            if (check(X,Z,Y,Q@X,p)<tol).all().item():break
    return X,Z,Y,i+1
