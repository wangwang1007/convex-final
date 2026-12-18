"""Untimed diagnostic. Independent high-accuracy OSQP reference, no polishing."""
from bench import *
import osqp
import scipy.sparse as sp
import numpy as np
with (here/'diagnosis.csv').open('w',newline='') as f:
    writer=None
    for mode,n,seed in [('script',10,5),('script',25,1),('paper',50,5)]:
        args=dataset(n,mode,seed)
        Q,p,A,l,h=[a.detach().numpy() for a in args]
        ref=np.zeros_like(p)
        deriv=np.zeros_like(p)
        active=np.zeros_like(p,dtype=bool)
        margin=1.
        for j in range(32):
            model=osqp.OSQP()
            model.setup(P=sp.csc_matrix(Q[j]),q=p[j,:,0],A=sp.eye(n,format='csc'),l=l[j,:,0],u=h[j,:,0],
                        eps_abs=1e-11,eps_rel=1e-11,max_iter=100000,polish=False,verbose=False)
            sol=model.solve()
            assert sol.info.status=='solved'
            ref[j,:,0]=sol.x
            dist=np.minimum(sol.x-l[j,:,0],h[j,:,0]-sol.x)
            active[j,:,0]=act=np.abs(sol.y)>1e-7
            assert (act==(dist<1e-7)).all()
            margin=min(margin,np.min(np.where(act,np.abs(sol.y),dist)))
            free=~act
            deriv[j,free,0]=np.linalg.solve(Q[j][np.ix_(free,free)],-np.ones(free.sum()))
        for exp in [3,5]:
            for aa in (False,True):
                x,dq,dp,info,*_=solve(args,10.**-exp,aa)
                x=x.numpy()
                v=x+info['y'].numpy()
                mask=(v<l)|(v>h)
                diff=dp.numpy()-deriv
                row=dict(mode=mode,n=n,seed=seed,exp=exp,aa=int(aa),margin=margin,
                         n_mask_diff=int((mask!=active).sum()),
                         x_error=np.linalg.norm(x-ref)/np.linalg.norm(ref),
                         dp_error=np.linalg.norm(diff)/np.linalg.norm(deriv))
                print(row)
                if writer is None:
                    writer=csv.DictWriter(f,fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
