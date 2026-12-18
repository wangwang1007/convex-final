from common import *
from concurrent.futures import ThreadPoolExecutor
from threadpoolctl import threadpool_limits
sizes=[10,25,50,100,250,500,740,1000]
def solve_one(args):
    q,p,l,h=args
    for tol in (1e-10,1e-12,2e-13):
        sol=ref_single(q,p,l,h,tol)
        x,y=sol.x,sol.y
        dist=np.minimum(x-l,h-x)
        station=np.max(abs(q@x+p+y))
        violation=np.max(np.maximum(0,-dist))
        pg=np.max(abs(x-np.clip(x-q@x-p,l,h)))
        # Require each component to be either clearly interior or tightly bound with a signed multiplier.
        threshold=1e-8 if tol==1e-10 else 1e-10
        lower=(y < -threshold)&(abs(x-l)<threshold)
        upper=(y > threshold)&(abs(x-h)<threshold)
        free=(abs(y)<threshold)&(dist>threshold)
        if sol.info.status=='solved' and max(violation,station,pg)<threshold and (lower|upper|free).all():
            break
    else:
        raise ArithmeticError((sol.info.status,station,violation,pg,dist.min(),abs(y).max()))
    dp=np.zeros_like(p)
    if free.any():
        dp[free]=la.solve(q[np.ix_(free,free)],-np.ones(free.sum()),assume_a="pos")
    margin=np.where(free,dist,abs(y)).min()
    stats=np.array([tol,sol.info.iter,station,violation,pg,margin])
    return x,y,dp,stats
def get_ref(args):
    Q,p,A,l,h=args
    jobs=zip(Q.numpy(),p[:,:,0].numpy(),l[:,:,0].numpy(),h[:,:,0].numpy())
    with threadpool_limits(limits=1,user_api='blas'),ThreadPoolExecutor(3) as pool:
        out=list(pool.map(solve_one,jobs))
    return [np.stack(z) for z in zip(*out)]
def path_for(n,mode,seed):
    return here/'reference'/f'{n}-{mode}-{seed}.npz'
if __name__=='__main__':
    (here/'reference').mkdir(exist_ok=True)
    for n in sizes:
        for mode in ['script','paper']:
            for seed in range(10):
                path=path_for(n,mode,seed)
                if path.is_file():continue
                start=time.perf_counter()
                x,y,dp,stats=get_ref(data(n,mode,seed))
                tmp=path.with_suffix('.tmp.npz')
                np.savez_compressed(tmp,x=x,y=y,dp=dp,stats=stats)
                tmp.replace(path)
                print(time.strftime('%H:%M:%S'),n,mode,seed,round(time.perf_counter()-start,2),stats[:,4].max(),stats[:,5].min(),flush=True)
    print('DONE')
