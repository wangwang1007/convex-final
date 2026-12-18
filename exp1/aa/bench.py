"""Run paired CPU benchmarks, from the exp1 directory. No KKT polishing."""
import os,sys,csv,time,gc
from pathlib import Path
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[k]='4'
os.environ['MPLBACKEND']='Agg'
here=Path(__file__).resolve().parent
root=here.parent
sys.path[:0]=[str(root/'vendor'/d) for d in ['scqpth','scqpth_bench']]
import torch
from experiments.utils import create_box_qp_data
from scqpth.control import scqpth_control
from scqpth.scqpth import SCQPTHNet as Original
from paired_solver import SCQPTHNet

def dataset(n,mode,seed):
    Q,p,A,l,h,*_=create_box_qp_data(n,32,.50,seed=seed)
    if mode=='paper': l,h=l*n,h*n
    return Q,p,A,l,h

def solve(args,eps,aa,trace=False,original=False):
    Q,p,A,l,h=args
    Q.grad=p.grad=None
    ctrl=scqpth_control(eps_abs=eps,eps_rel=eps,aa=aa,trace=trace)
    model=(Original if original else SCQPTHNet)(ctrl)
    upstream=torch.ones_like(p,dtype=torch.float32)
    start=time.perf_counter()
    x=model.forward(Q,p,A,l,h)
    mid=time.perf_counter()
    x.backward(upstream)
    end=time.perf_counter()
    return x.detach(),Q.grad,p.grad,ctrl.get('info'),mid-start,end-mid

def inf(x):return x.abs().amax(1,keepdim=True)

@torch.no_grad()
def metrics(args,result,eps):
    Q,p,A,l,h=args
    x,dq,dp,info,ft,bt=result
    z,y=info['z'],info['y']
    qx=Q@x
    pr=inf(x-z)
    du=inf(qx+p+y)
    rp=pr/(eps*(1+torch.maximum(inf(x),inf(z))))
    rd=du/(eps*(1+torch.maximum(inf(qx),torch.maximum(inf(p),inf(y)))))
    ok=(torch.maximum(rp,rd)<1).sum().item()
    violation=inf(x-x.clamp(l,h)).max().item()
    assert ok==int(info['is_optimal'].sum()),(ok,info['is_optimal'])
    assert all(torch.isfinite(t).all().item() for t in (x,z,y,dq,dp))
    # For feasible z, convexity bounds f(z)-f* by max_w grad f(z)'(z-w) on the box.
    qz=Q@z
    obj=(z*(0.5*qz+p)).sum(1)
    g=qz+p
    gap=((z-torch.where(g>=0,l,h))*g).sum(1)
    relgap=gap/(1+obj.abs())
    fac,attempt,reject=info['stats']
    return dict(iterations=1+info['iter'],forward=ft,backward=bt,total=ft+bt,
        converged=ok,infeasible=int(info['is_infeas'].sum()),primal=pr.max().item(),
        dual=du.max().item(),residual_ratio=torch.maximum(rp,rd).max().item(),
        max_violation=violation,mean_relative_gap_bound=relgap.mean().item(),
        worst_relative_gap_bound=relgap.max().item(),refactors=fac,attempts=attempt,rejected=reject)

def pair(args,eps,first):
    rows={}
    for aa in [first,not first]:
        out=solve(args,eps,aa)
        row=metrics(args,out,eps)
        rows[aa]=row
        x,dq,dp=out[:3]
        if aa==first:
            prev=x,dp
        else:
            for label,t,s in zip(('x','dp'),(x,dp),prev):
                rows[True][label+'_relative_diff']=((t-s).norm()/(s if aa else t).norm().clamp_min(1e-12)).item()
        del out,x,dq,dp
    return rows

def pilot():
    for n in [25,100,250]:
        for mode in ['script','paper']:
            args=dataset(n,mode,37)
            for eps in [1e-3,1e-5]:
                if n==25:
                    ref=solve(args,eps,False,original=True)
                    same=solve(args,eps,False)
                    assert all(torch.equal(a,b) for a,b in zip(ref[:3],same[:3]))
                rows=pair(args,eps,False)
                for aa,r in rows.items():
                    print(n,mode,eps,aa,r['iterations'],round(r['forward'],4),r['converged'],r['rejected'],r['attempts'],round(r['residual_ratio'],3))

def main():
    path=here/'paired.csv'
    done=set()
    if path.exists():
        with path.open() as f:
            done={(int(r['n']),r['mode'],int(r['exp']),int(r['seed'])) for r in csv.DictReader(f)}
    print(torch.__version__,torch.get_num_threads(),time.ctime())
    pair(dataset(25,'paper',38),1e-3,False)
    with path.open('a',newline='') as f:
        writer=None
        for n in (10,25,50,100,250,500,740,1000):
            for exp in (3,5):
                for mode in ('script','paper'):
                    for seed in range(10):
                        if (n,mode,exp,seed) in done:continue
                        first=bool(seed%2)
                        res=pair(dataset(n,mode,seed),10.**-exp,first)
                        entry=dict(n=n,mode=mode,exp=exp,seed=seed,aa_first=int(first))
                        for aa,prefix in [(False,'base_'),(True,'aa_')]:
                            entry.update({prefix+k:v for k,v in res[aa].items()})
                        if writer is None:
                            writer=csv.DictWriter(f,fieldnames=list(entry))
                            if not f.tell():writer.writeheader()
                        writer.writerow(entry)
                        f.flush()
                        print(time.strftime('%H:%M:%S'),n,exp,mode,seed,*[(r['iterations'],round(r['forward'],4),r['converged']) for r in (res[False],res[True])],flush=True)
                    gc.collect()
    print('DONE',time.ctime())
if __name__=='__main__':
    (pilot if '--pilot' in sys.argv else main)()
