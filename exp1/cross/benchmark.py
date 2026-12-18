"""Run the four paper baselines and the joint differentiable layer, one at a time."""
from pathlib import Path
import sys,os,csv,time,gc,warnings,contextlib,io,importlib
here=Path(__file__).resolve().parent
root=here.parent
sys.path[:0]=[str(root),str(root/'joint')]
import run
from compare import JointBox,load_ref,sizes
import compare
import torch
import numpy as np
from kkt.bench import magnitude,divergence
clock=time.perf_counter
parts=here/'parts'
parts.mkdir(exist_ok=True)
def methods(n):
    return ['SCQPTH','LQP','QPTH']+(['Cvxpylayers'] if n<=500 else [])+['AA-KKT']

# Capture the iteration count returned by the solver, without changing any step.
steps={}
def observe(mod,func,key):
    orig=getattr(mod,func)
    def capture(*args,**kwargs):
        s=orig(*args,**kwargs)
        steps[key]=int(s['iter'])+1
        return s
    setattr(mod,func,capture)
observe(importlib.import_module('lqp_py.solve_box_qp_admm_torch'),'torch_solve_box_qp','LQP')
observe(importlib.import_module('scqpth.scqpth'),'scqpth_solve','SCQPTH')
observe(compare,'scqpth_solve','AA-KKT')

@torch.no_grad()
def measure(data,x,dQ,dp,ref):
    Q,p,A,l,h,_,_=data
    x=x.reshape_as(p)
    xr,_,pr=ref
    g=Q@x+p
    pg=(x-(x-g).clamp(l,h)).abs().amax((1,2))
    clip=x.clamp(l,h)
    v=(x-clip).abs().amax((1,2))
    delta=clip-xr
    obj=(delta*(.5*(Q@(clip+xr))+p)).sum((1,2)).abs()
    err,norm=[],[]
    for j in range(0,32,4):
        a,b=pr[j:j+4],xr[j:j+4]
        qr=.5*(a@b.mT+b@a.mT)
        block=dQ[j:j+4]
        # Symmetric perturbations of the SPD Hessian.
        u,w=divergence(.5*(block+block.mT),qr)
        err.append(u)
        norm.append(w)
    out=dict(pg=pg,violation=v,obj_feas_abs=obj)
    for k,(e,n) in [('x',divergence(x,xr)),('dp',divergence(dp,pr)),('dQ',(torch.cat(err),torch.cat(norm)))]:
        assert (n>0).all()
        out.update({k+'_err':e,k+'_norm':n,k+'_rel':e/n})
    return {k:t.tolist() for k,t in out.items()}

def trial(model,name,data,ref,n,e,seed,mode,pos):
    Q0,p0,A,l,u,G,h=data
    Q=Q0.detach().requires_grad_()
    p=p0.detach().requires_grad_()
    dl=torch.ones((32,n) if name=='QPTH' else (32,n,1))
    eps=10.**(-e)
    steps.clear()
    record=io.StringIO()
    with warnings.catch_warnings(record=True) as ws,contextlib.redirect_stdout(record):
        warnings.simplefilter('once')
        start=clock()
        if name=='AA-KKT':
            x=JointBox.apply(Q,p,l,u,eps)
        elif name=='SCQPTH':
            x=model.forward(Q=Q,p=p,A=A,lb=l,ub=u)
        elif name=='LQP':
            x=model.forward(Q=Q,p=p,A=None,b=None,lb=l,ub=u)
        elif name=='QPTH':
            x=model(Q,p[:,:,0],G,h[:,:,0],torch.empty(0,dtype=Q.dtype),torch.empty(0,dtype=Q.dtype))
        elif name=='Cvxpylayers':
            x=model(torch.linalg.cholesky(Q,upper=True),p[:,:,0],G,h[:,:,0],solver_args=run.control_scs)[0]
        forward=clock()-start
        start=clock()
        if name=='Cvxpylayers':x.sum().backward()
        else:x.backward(dl)
        backward=clock()-start
    assert Q.grad is not None and p.grad is not None
    if name in ['LQP','SCQPTH','AA-KKT']:assert name in steps
    note=' | '.join(dict.fromkeys(' '.join(str(m.message).split())[:240] for m in ws if not issubclass(m.category,DeprecationWarning)))
    stdout=' '.join(record.getvalue().split())[:260]
    values=measure(data,x.detach(),Q.grad,p.grad,ref)
    meta=dict(mode=mode,n=n,exp=e,seed=seed,method=name,position=pos,forward=forward,backward=backward,
              total=forward+backward,steps=steps.get(name,''),warnings=note,stdout=stdout)
    rows=[dict(**meta,sample=i,**{k:v[i] for k,v in values.items()}) for i in range(32)]
    return rows

def valid(rows,key):
    return len(rows)==32 and all(tuple(str(r[k]) for k in ['n','mode','exp','seed','method'])==tuple(map(str,key))
        and int(r['sample'])==i and float(r['total'])>0 and all(k in r for k in ('pg','x_rel','dp_rel','dQ_rel'))
        for i,r in enumerate(rows))

def done(path,key):
    if not path.exists():return False
    try:
        with path.open(encoding='utf8',newline='') as f:return valid(list(csv.DictReader(f)),key)
    except (ValueError,KeyError,TypeError,UnicodeError,csv.Error):return False

def task(n,mode,e,seed,models):
    names=methods(n)
    shift=(seed+(mode=='paper')*2+(e==5))%len(names)
    names=names[shift:]+names[:shift]
    todo=[]
    for pos,name in enumerate(names):
        key=(n,mode,e,seed,name)
        path=parts/('-'.join(map(str,key))+'.csv')
        if not done(path,key):todo.append((pos,name,path,key))
    if not todo:return
    Q,p,A,l,u,G,h=run.create_box_qp_data(n,32,.5,seed=seed,requires_grad=False)
    if mode=='paper':
        l,u=l*n,u*n
        h=torch.cat((-l,u),dim=1)
    data=(Q,p,A,l,u,G,h)
    ref=load_ref(n,mode,seed)
    for pos,name,path,key in todo:
        versions=[v._version for v in data]
        rows=trial(models.get(name),name,data,ref,n,e,seed,mode,pos)
        assert versions==[v._version for v in data]
        assert valid(rows,key)
        tmp=path.with_suffix('.tmp')
        with tmp.open('w',newline='',encoding='utf8') as f:
            w=csv.DictWriter(f,fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(path)
        print(time.strftime('%H:%M:%S'),*key,round(rows[0]['total'],4),rows[0]['steps'],format(max(r['pg'] for r in rows),'.3g'),flush=True)

if __name__=='__main__':
    print(time.ctime(),sys.version,torch.__version__,torch.get_num_threads())
    for n in sizes:
        for e in (3,5):
            mdl=run.models_for(n,10.**(-e))
            for seed in range(10):
                for mode in ('script','paper'):
                    task(n,mode,e,seed,mdl)
                    if n>=250:gc.collect()
            del mdl
            gc.collect()
    print(time.ctime(),'DONE')
