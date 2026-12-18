import os,sys,time
from pathlib import Path
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[k]='4'
os.environ['MPLBACKEND']='Agg'
here=Path(__file__).resolve().parent
root=here.parent
sys.path[:0]=[str(root/'vendor'/k) for k in ('scqpth','scqpth_bench')]
import numpy as np
import torch
from scqpth.scqpth import scqpth_solve, scqpth_grad, SCQPTHNet
from scqpth.control import scqpth_control
from experiments.utils import create_box_qp_data
import osqp, scipy.sparse as sp, scipy.linalg as la
def data(n,mode,seed):
    Q,p,A,l,h,*_=create_box_qp_data(n,32,.5,seed=seed,requires_grad=False)
    if mode=='paper': l,h=l*n,h*n
    return Q,p,A,l,h

def ref_single(q,p,l,h,tol=1.e-10):
    m=osqp.OSQP()
    m.setup(P=sp.triu(sp.csc_matrix(q),format='csc'),q=p,A=sp.eye(len(q),format='csc'),l=l,u=h,
            eps_abs=tol,eps_rel=tol,max_iter=100000,polish=False,verbose=False)
    r=m.solve()
    return r
if __name__=='__main__':
    for n in (100,500,1000):
        for mode in ('script','paper'):
            Q,p,A,l,h=data(n,mode,39)
            t=time.perf_counter()
            sol=ref_single(Q[0].numpy(),p[0,:,0].numpy(),l[0,:,0].numpy(),h[0,:,0].numpy())
            print(n,mode,sol.info.status,sol.info.iter,time.perf_counter()-t,sol.info.pri_res,sol.info.dua_res)
