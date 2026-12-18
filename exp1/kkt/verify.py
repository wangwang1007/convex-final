"""Regression checks against vendor SCQPTH and directional finite differences."""
from bench import *
from reference import ref_single

def audit():
    checks=[]
    for mode,n,seed in [('script',10,5),('script',25,1),('paper',50,5),('paper',100,0)]:
        args=data(n,mode,seed)
        Q,p,A,l,h=args
        for eps in [1e-3,1e-5]:
            ctrl=scqpth_control(eps_abs=eps,eps_rel=eps)
            s=scqpth_solve(*args,ctrl)
            t=s['x'],s['z'],s['y']
            q=Q.detach().requires_grad_()
            c=p.detach().requires_grad_()
            x=SCQPTHNet(ctrl).forward(q,c,A,l,h)
            x.backward(torch.ones_like(c,dtype=torch.float32))
            g=original_backward(*args,*t)
            assert all(torch.equal(a,b) for a,b in zip([x,q.grad,c.grad],[t[0],*g]))
            q.grad=c.grad=None
            a=KKTBox.apply(q,c,l,h,eps)
            a.sum().backward()
            u=polish(Q,p,l,h,*t)[:3]
            g=original_backward(*args,*u)
            assert all(torch.equal(a,b) for a,b in zip([a,q.grad,c.grad],[u[0],*g]))
            print('identical layer and benchmark x,dQ,dp',mode,n,seed,eps)
        with np.load(path_for(n,mode,seed)) as rf:
            for j in (0,1,2,3):
                q,p0,lo,hi=Q[j].numpy(),p[j,:,0].numpy(),l[j,:,0].numpy(),h[j,:,0].numpy()
                xr,dp=rf['x'][j],rf['dp'][j]
                dq=.5*(np.outer(dp,xr)+np.outer(xr,dp))
                rng=np.random.default_rng(seed*101+n+j)
                for field in ('Q','p'):
                    vec=rng.normal(size=(n,n) if field=='Q' else n)
                    if field=='Q':vec=(vec+vec.T)*.5
                    vec/=np.linalg.norm(vec)
                    expect=((dq if field=='Q' else dp)*vec).sum()
                    for delta in (1e-5,1e-6,1e-7):
                        sols=[ref_single(q+v*vec if field=='Q' else q,p0+v*vec if field=='p' else p0,lo,hi,1e-12) for v in (delta,-delta)]
                        if all(r.info.status=='solved' and np.array_equal(abs(r.y)>1e-8,abs(rf['y'][j])>1e-8) for r in sols):
                            break
                    else:raise ArithmeticError("no stable perturbation")
                    fd=(sols[0].x-sols[1].x).sum()/(2*delta)
                    checks.append(dict(mode=mode,n=n,seed=seed,sample=j,parameter=field,step=delta,analytic=expect,central=fd,scaled_diff=abs(fd-expect)/(1+abs(expect))))
    write_rows(here/'finite_difference.csv',checks)
    print(len(checks),'checks. Max |fd-analytic|/(1+|analytic|)',max(r['scaled_diff'] for r in checks))

if __name__=='__main__':audit()
