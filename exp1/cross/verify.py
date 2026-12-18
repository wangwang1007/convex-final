"""Independent untimed reproduction of the surprising LQP result with vendor code."""
from pathlib import Path
import sys,csv
here=Path(__file__).resolve().parent
root=here.parent
sys.path.insert(0,str(root))
import run
import torch
import numpy as np
from lqp_py.solve_box_qp_admm_torch import torch_solve_box_qp

def verify(mode):
    n=1000
    seed=0
    eps=1e-3
    Q,p,A,l,u,G,h=run.create_box_qp_data(n,32,.5,seed=seed)
    if mode=='paper':l,u=l*n,u*n
    with np.load(root/'kkt'/f'reference/{n}-{mode}-{seed}.npz') as ref:
        xr=torch.from_numpy(ref['x']).unsqueeze(-1)
        dp=torch.from_numpy(ref['dp']).unsqueeze(-1)
    model=run.models_for(n,eps)['LQP']
    x=model.forward(Q=Q,p=p,A=None,b=None,lb=l,ub=u)
    x.backward(torch.ones((32,n,1)))
    with torch.no_grad():
        ctrl=run.box_qp_control(max_iters=10000,eps_rel=eps,eps_abs=eps,verbose=True)
        s=torch_solve_box_qp(Q,p,None,None,l,u,ctrl)
        assert torch.equal(x,s['x'])
        with (here/'parts'/f'{n}-{mode}-3-{seed}-LQP.csv').open() as f:rows=list(csv.DictReader(f))
        assert s['iter']+1==int(rows[0]['steps'])
        def pg(t):
            return (t-(t-Q@t-p).clamp(l,u)).abs().amax((1,2))
        def rel(a,b):
            return (a-b).flatten(1).norm(dim=1)/b.flatten(1).norm(dim=1)
        vals={'x_rel':rel(x,xr),'dp_rel':rel(p.grad,dp),'pg':pg(x)}
        vals['dQ_rel']=torch.cat([rel(Q.grad[j:j+4],.5*(dp[j:j+4]@xr[j:j+4].mT+xr[j:j+4]@dp[j:j+4].mT)) for j in range(0,32,4)])
        for k,v in vals.items():
            np.testing.assert_allclose(v.numpy(),[float(r[k]) for r in rows],rtol=1e-9,atol=1e-11)
        print(mode,'all 32 samples match; steps',s['iter']+1,'pooled x relative error',float((x-xr).norm()/xr.norm()),
              'maximum PG',float(pg(x).max()),'reference maximum PG',float(pg(xr).max()))
        assert pg(xr).max()<1e-8
if __name__=='__main__':
    verify('script')
    verify('paper')
    print('DONE')
