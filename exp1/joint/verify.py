"""Untimed layer checks, independent directional derivatives and convergence traces."""
from compare import *
from paired_solver import SCQPTHNet as Accelerated
from common import ref_single

def save_csv(name,rows):
    with (here/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def test_layers(args,e):
    Q,p,A,l,h=args
    eps=10.**(-e)
    grads={}
    for a in (0,1):
        state,_,_=solve(args,eps,bool(a))
        for b in (0,1):
            name=models[a+2*b]
            q=Q.detach().requires_grad_()
            c=p.detach().requires_grad_()
            if b:
                expected=polish(Q,p,l,h,*state)[:3]
                x=(JointBox if a else KKTBox).apply(q,c,l,h,eps)
            else:
                expected=state
                control=scqpth_control(eps_abs=eps,eps_rel=eps,aa=bool(a))
                x=(Accelerated if a else SCQPTHNet)(control)(q,c,A,l,h)
            x.backward(torch.ones_like(c,dtype=torch.float32))
            g=original_backward(*args,*expected)
            assert all(torch.equal(u,v) for u,v in zip([x,q.grad,c.grad],[expected[0],*g])),name
            grads[name]=g
    return grads

def check_anomaly(args,mode,n,seed,grads):
    Q,p,A,l,h=args
    with (here/'parts'/f'{n}-{mode}-{seed}-3.csv').open() as f:
        affected=sorted({int(r['sample']) for r in csv.DictReader(f) if int(r['mask_wrong'])})
    assert affected
    xr,yr,pr=load_ref(n,mode,seed)
    for j in affected:
        q,b,lo,hi=Q[j].numpy(),p[j,:,0].numpy(),l[j,:,0].numpy(),h[j,:,0].numpy()
        active=abs(yr[j,:,0].numpy())>1e-10
        for i,field in enumerate(('Q','p')):
            reference=pr[j] if i else .5*(pr[j]@xr[j].T+xr[j]@pr[j].T)
            # Test the direction of the largest gradient discrepancy in this sample.
            delta=max([g[i][j]-reference for g in grads.values()],key=lambda t: t.norm().item())
            direction=(delta/delta.norm()).numpy()
            vec=direction.reshape(reference.shape[0],-1) if not i else direction[:,0]
            for step in (1e-5,1e-6,1e-7,1e-8):
                sols=[ref_single(q if i else q+s*vec,b+s*vec if i else b,lo,hi,1e-12) for s in (step,-step)]
                if all(u.info.status=='solved' and np.array_equal(abs(u.y)>1e-8,active) for u in sols):break
            else:raise ValueError('No stable step')
            fd=(sols[0].x-sols[1].x).sum()/(2*step)
            vals={'reference':(reference.numpy()*direction).sum()}
            vals.update({m:(g[i][j].numpy()*direction).sum() for m,g in grads.items()})
            yield dict(mode=mode,n=n,seed=seed,sample=j,exp=3,parameter=field,step=step,fd=fd,**vals,
                     **{k+'_diff':abs(v-fd)/(1+abs(fd)) for k,v in vals.items()})

if __name__=='__main__':
    checks=[]
    for mode,n,seed in [('script',10,5),('script',25,1),('paper',50,5),('script',100,0),('paper',100,0)]:
        args=data(n,mode,seed)
        for e in (3,5):
            grads=test_layers(args,e)
            print('all four layers exactly equal to benchmark x,dQ,dp',mode,n,seed,e,flush=True)
            if e==3 and seed:
                checks.extend(check_anomaly(args,mode,n,seed,grads))
    save_csv('anomaly_fd.csv',checks)
    print('directional checks',len(checks),{k:max(r[k+'_diff'] for r in checks) for k in ['reference']+models})
    traces=[]
    for mode in ('script','paper'):
        args=data(250,mode,0)
        with (here/'parts'/f'250-{mode}-0-5.csv').open() as f:
            counts={r['method']:int(r['iterations']) for r in csv.DictReader(f)}
        for a in (0,1):
            _,_,info=solve(args,1e-5,bool(a),True)
            assert counts[models[a]]==info['iter']+1
            for step,pri,dual in info['trace']:
                traces.append(dict(mode=mode,n=250,seed=0,exp=5,method=models[a],iteration=step,primal=pri,dual=dual,ratio=max(pri,dual)))
    save_csv('trace.csv',traces)
    refs=[]
    for p in sorted((root/'kkt'/'reference').glob('*.npz')):
        with np.load(p) as f:
            assert all(np.isfinite(f[k]).all() for k in ['x','y','dp','stats'])
            refs.append(f['stats'])
    stats=np.vstack(refs)
    assert len(stats)==5120
    print('reference maxima station, violation, pg and minimum margin',stats[:,2:5].max(0),stats[:,5].min())
    print('DONE')
