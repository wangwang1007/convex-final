"""Paired four-way ablation on the original box-QP experiment."""
import sys,os,time,csv,gc
from pathlib import Path
here=Path(__file__).resolve().parent
root=here.parent
sys.path[:0]=[str(root/'kkt'),str(root/'aa')]
from common import torch,np,scqpth_control,data,SCQPTHNet
from polish import polish, original_backward, KKTBox
from reference import path_for,sizes
from bench import evaluate
from paired_solver import scqpth_solve
clock=time.perf_counter
models=['SCQPTH','AA','KKT','AA-KKT']

def solve(args,eps,aa,trace=False):
    ctrl=scqpth_control(eps_abs=eps,eps_rel=eps,aa=aa,trace=trace)
    t=clock()
    sol=scqpth_solve(*args,ctrl)
    dt=clock()-t
    return (sol['x'],sol['z'],sol['y']),dt,{k:sol[k] for k in ('iter','stats','is_optimal','trace','is_infeas')}

class JointBox(torch.autograd.Function):
    """AA followed by guarded KKT polishing. Q,p Jacobian products as in SCQPTH."""
    @staticmethod
    def forward(ctx,Q,p,l,h,eps):
        if l.requires_grad or h.requires_grad:
            raise ValueError('Bounds must be constant')
        A=torch.eye(Q.shape[1],dtype=Q.dtype).expand_as(Q).contiguous()
        state,_,_=solve((Q,p,A,l,h),eps,True)
        x,z,y,_=polish(Q,p,l,h,*state)
        ctx.save_for_backward(x,z,y,Q,A,l,h)
        return x
    @staticmethod
    def backward(ctx,dout):
        from scqpth.scqpth import scqpth_grad
        x,z,y,Q,A,l,h=ctx.saved_tensors
        dq,dp,*_=scqpth_grad(dout.contiguous(),x,z,y,Q,A,l,h,eps=1e-6)
        return dq,dp,None,None,None

def load_ref(n,mode,seed):
    with np.load(path_for(n,mode,seed)) as f:
        assert f['stats'][:,4].max()<1e-8
        return [torch.from_numpy(f[k]).unsqueeze(2) for k in ('x','y','dp')]

@torch.no_grad()
def run(args,ref,n,mode,seed,e):
    Q,p,A,l,h=args
    meta={}
    states={}
    status={}
    rows=[]
    eps=10.**(-e)
    # Identical ADMM prefix shared within each ablation pair.
    for a in [seed%2,1-seed%2]:
        state,dt,info=solve(args,eps,bool(a))
        t=clock()
        X,Z,Y,st=polish(Q,p,l,h,*state)
        cost=clock()-t
        for k,tr,extra in [(a,state,0.),(a+2,(X,Z,Y),cost)]:
            states[k]=tr
            status[k]=st if k>=2 else [('none',0)]*32
            fac,attempt,reject=info['stats']
            meta[k]=dict(mode=mode,n=n,exp=e,seed=seed,method=models[k],iterations=info['iter']+1,
                         admm=dt,polish=extra,forward=dt+extra,refactors=fac,attempts=attempt,rejected=reject,
                         converged=int(info['is_optimal'].sum()),infeasible=int(info['is_infeas'].sum()))
    # Rotate the order of backward evaluations. All model states are tiny compared with Q.
    order=[(seed+i+(e==5)*2)%4 for i in range(4)]
    for pos,k in enumerate(order):
        t=clock()
        grads=original_backward(*args,*states[k])
        elapsed=clock()-t
        meta[k].update(backward=elapsed,total=meta[k]['forward']+elapsed,backward_order=pos)
        metrics=evaluate(args,states[k],grads,ref)
        del grads
        for j,(reason,count) in enumerate(status[k]):
            rows.append(dict(**meta[k],sample=j,status=reason,rounds=count,**{name:v[j] for name,v in metrics.items()}))
    rows.sort(key=lambda row:(models.index(row['method']),row['sample']))
    return rows

def validate(rows,n,mode,seed,e):
    if len(rows)!=128:return False
    for i,r in enumerate(rows):
        if not all(str(r.get(key))==str(v) for key,v in
          dict(n=n,mode=mode,seed=seed,exp=e,method=models[i//32],sample=i%32).items()):return False
        if not all(np.isfinite(float(r[x])) for x in ['total','pg','x_rel','dp_rel','dQ_rel']):return False
    return True

def finished(path,*key):
    if not path.is_file():return False
    try:
        with path.open(newline='') as f:return validate(list(csv.DictReader(f)),*key)
    except (ValueError,KeyError,TypeError,csv.Error,UnicodeError):return False

if __name__=='__main__':
    parts=here/'parts'
    parts.mkdir(exist_ok=True)
    print(time.ctime(),torch.__version__,torch.get_num_threads())
    run(data(25,'paper',0),load_ref(25,'paper',0),25,'paper',0,3)
    for n in sizes:
        for mode in ['script','paper']:
            for seed in range(10):
                todo=[]
                for e in [3,5]:
                    path=parts/f'{n}-{mode}-{seed}-{e}.csv'
                    if not finished(path,n,mode,seed,e):todo.append((path,e))
                if not todo:continue
                ref=load_ref(n,mode,seed)
                args=data(n,mode,seed)
                for path,e in todo:
                    rows=run(args,ref,n,mode,seed,e)
                    assert validate(rows,n,mode,seed,e)
                    tmp=path.with_suffix('.tmp')
                    with tmp.open('w',newline='') as f:
                        w=csv.DictWriter(f,fieldnames=list(rows[0]))
                        w.writeheader()
                        w.writerows(rows)
                        f.flush()
                        os.fsync(f.fileno())
                    tmp.replace(path)
                    print(time.strftime('%H:%M:%S'),n,mode,seed,e,[(r['iterations'],round(r['forward'],4),r['converged']) for r in rows[::32]],sum(r['status']=='accepted' for r in rows[96:]),flush=True)
                del args,ref
            gc.collect()
    print(time.ctime(),'DONE')
