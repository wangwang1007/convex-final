"""Small matched solution-accuracy test. Run refs.py first. No change to any solver."""
from pathlib import Path
import sys,time,csv,os,gc,warnings,io,contextlib,math
here=Path(__file__).resolve().parent
root=here.parent
sys.path.insert(0,str(root/'cross'))
import benchmark as bench
from benchmark import run,torch,np
from refs import modes,sizes,test,folder
cal=[0,1]
targets=[3,5]
grid=list(range(3,13))
methods=bench.methods(100)
checks=here/'checks'
raw=here/'parts'
for f in [checks,raw]:f.mkdir(exist_ok=True)

def read(p):
    with p.open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def write(p,rows):
    tmp=p.with_suffix('.tmp')
    with tmp.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(p)

def problem(n,mode,seed):
    Q,p,A,l,h,G,b=run.create_box_qp_data(n,32,.5,seed=seed,requires_grad=False)
    if mode=='paper':
        l,h=l*n,h*n
        b=torch.cat((-l,h),dim=1)
    return Q,p,A,l,h,G,b

def heldout_ref(n,mode,seed):
    with np.load(folder/f'{n}-{mode}-{seed}.npz') as f:
        assert f['stats'][:,4].max()<1e-8
        return [torch.from_numpy(f[k]).unsqueeze(-1) for k in ('x','y','dp')]

def model(name,cvx,e):
    eps=10.**-e
    if name=='SCQPTH':return run.SCQPTHNet(run.scqpth_control(eps_abs=eps,eps_rel=eps))
    if name=='LQP':return run.SolveBoxQP(control=run.box_qp_control(max_iters=10000,eps_abs=eps,eps_rel=eps))
    if name=='QPTH':return run.QPFunction(eps=eps,verbose=0,notImprovedLim=3,maxIter=20,check_Q_spd=False)
    if name=='Cvxpylayers':
        run.control_scs={'max_iters':10000,'eps':eps}
        return cvx
    if name=='AA-KKT':return None
    raise KeyError(name)

def probe(name,cvx,e,data,ref):
    net=model(name,cvx,e)
    q,p,A,l,u,G,h=data
    q=q.detach().requires_grad_()
    p=p.detach().requires_grad_()
    bench.steps.clear()
    with warnings.catch_warnings(record=True) as notes,contextlib.redirect_stdout(io.StringIO()) as printed:
        if name=='AA-KKT':x=bench.JointBox.apply(q,p,l,u,10.**-e)
        elif name=='SCQPTH':x=net.forward(Q=q,p=p,A=A,lb=l,ub=u)
        elif name=='LQP':x=net.forward(Q=q,p=p,A=None,b=None,lb=l,ub=u)
        elif name=='QPTH':x=net(q,p[:,:,0],G,h[:,:,0],torch.empty(0,dtype=q.dtype),torch.empty(0,dtype=q.dtype))
        elif name=='Cvxpylayers':x=net(torch.linalg.cholesky(q,upper=True),p[:,:,0],G,h[:,:,0],solver_args=run.control_scs)[0]
    vals=(x.detach().reshape_as(p)-ref).norm(dim=1)/ref.norm(dim=1)
    assert torch.isfinite(vals).all()
    return float(vals.max()),bench.steps.get(name,''),' '.join(printed.getvalue().split())[:160]+' '.join(str(m.message)[:120] for m in notes)

def calibrate(n,mode,cvx,hist):
    candidates=[]
    selected=[]
    for name in methods:
        by_exp={}
        for e in grid:
            for seed in cal:
                dest=checks/f'{n}-{mode}-{name}-{e}-{seed}.csv'
                key=(mode,n,name,e,seed)
                if dest.exists():r=read(dest)[0]
                else:
                    if key in hist:
                        a=hist[key]
                        err,count,src,note=float(a['x_max']),a['steps'],'historical',a['warnings']+a['stdout']
                    else:
                        err,count,note=probe(name,cvx,e,problem(n,mode,seed),bench.load_ref(n,mode,seed)[0])
                        src='new'
                    r=dict(mode=mode,n=n,method=name,exp=e,seed=seed,x_max=err,steps=count,source=src,notes=note)
                    write(dest,[r])
                candidates.append(r)
                by_exp.setdefault(e,[]).append(r)
            worst=max(float(r['x_max']) for r in by_exp[e])
            print(time.strftime('%H:%M:%S'),'cal',n,mode,name,e,format(worst,'.3g'),flush=True)
            if worst<=10.**-max(targets):break
            if name in ['LQP','SCQPTH','AA-KKT'] and all(float(r['steps'])>=10000 for r in by_exp[e]):break
        worst={e:max(float(r['x_max']) for r in rows) for e,rows in by_exp.items()}
        for target in targets:
            ok=[e for e,x in worst.items() if x<=10.**-target]
            pick=min(ok) if ok else min(worst,key=lambda e:(worst[e],e))
            selected.append(dict(mode=mode,n=n,method=name,target=target,exp=pick,cal_pass=int(bool(ok)),cal_x_max=worst[pick]))
    return selected,candidates

def timed(n,mode,cvx,sel):
    work=[]
    for m in methods:
        for e in sorted({r['exp'] for r in sel if r['method']==m}):
            labels='|'.join(str(r['target']) for r in sel if r['method']==m and r['exp']==e)
            work.append((m,e,labels))
    for i,seed in enumerate(test):
        data=problem(n,mode,seed)
        ref=heldout_ref(n,mode,seed)
        k=(i*3+(mode=='paper'))%len(work)
        order=work[k:]+work[:k]
        if i%2:order=order[::-1]
        for pos,(name,e,labels) in enumerate(order):
            dest=raw/f'{n}-{mode}-{seed}-{name}-{e}.csv'
            if dest.exists():
                old=read(dest)
                assert bench.valid(old,(n,mode,e,seed,name)) and old[0]['targets']==labels
                continue
            ver=[t._version for t in data]
            net=model(name,cvx,e)
            rows=bench.trial(net,name,data,ref,n,e,seed,mode,pos)
            assert ver==[t._version for t in data] and bench.valid(rows,(n,mode,e,seed,name))
            for r in rows:
                r['targets']=labels
                assert all(math.isfinite(r[f]) for f in ['x_rel','dp_rel','dQ_rel','total','pg'])
            write(dest,rows)
            print(time.strftime('%H:%M:%S'),'test',n,mode,seed,name,e,labels,round(rows[0]['total'],4),format(max(r['x_rel'] for r in rows),'.3g'),flush=True)
        del data,ref
        gc.collect()

if __name__=='__main__':
    print(time.ctime(),torch.__version__,torch.get_num_threads(),flush=True)
    hist={(r['mode'],int(r['n']),r['method'],int(r['exp']),int(r['seed'])):r for r in read(root/'cross'/'batches.csv') if int(r['seed']) in cal}
    choices=[]
    allcal=[]
    for n in sizes:
        cvx=run.models_for(n,1e-3)['Cvxpylayers']
        for mode in modes:
            sel,checks_done=calibrate(n,mode,cvx,hist)
            choices+=sel
            allcal+=checks_done
            write(here/'calibration.csv',allcal)
            write(here/'selection.csv',choices)
            timed(n,mode,cvx,sel)
        del cvx
        gc.collect()
    print(time.ctime(),'DONE')
