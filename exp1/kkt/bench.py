"""Paired forward accuracy and backward accuracy test. No Anderson component."""
from polish import *
from reference import path_for,sizes
import csv
clock=time.perf_counter
def col(x):
    return x.reshape(len(x),-1)
def magnitude(x):
    return col(x).norm(dim=1)
def divergence(v,t):
    # Reference zero-gradient cases are reported separately.
    return magnitude(v-t),magnitude(t)

def evaluate(args,triple,grads,ref):
    Q,p,A,l,h=args
    x,z,y=triple
    dq,dp=grads
    xr,yr,pr=ref
    qx=Q@x
    val=lambda t: col(t*(.5*(Q@t)+p)).sum(1)
    gradient=qx+p
    assert all(torch.isfinite(v).all().item() for v in (x,z,y,dq,dp))
    gmask=(x+y<l)|(x+y>h)
    target=yr.abs()>1e-10
    # Block arithmetic keeps the peak memory below two units of a full batch Hessian.
    qerr,qnorm=[],[]
    for j in range(0,len(Q),4):
        a,b=pr[j:j+4],xr[j:j+4]
        qr=(a@b.mT+b@a.mT)*.5
        u,v=divergence(dq[j:j+4],qr)
        qerr.append(u)
        qnorm.append(v)
    out=dict(pg=col(residual(Q,p,x,l,h)).flatten(),station=norm(gradient+y).flatten(),
             violation=norm(x-x.clamp(l,h)).flatten(),obj_abs=(val(x)-val(xr)).abs(),
             obj_feas_abs=(val(x.clamp(l,h))-val(xr)).abs(),
             mask_wrong=col(gmask!=target).sum(1),n_active=col(target).sum(1))
    for lab,(err,den) in [('x',divergence(x,xr)),('dp',divergence(dp,pr)),('dQ',(torch.cat(qerr),torch.cat(qnorm)))]:
        out[lab+'_err']=err
        out[lab+'_norm']=den
        out[lab+'_rel']=torch.where(den>0,err/den,float('nan'))
    return {k:v.tolist() for k,v in out.items()}

def write_rows(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

@torch.no_grad()
def trial(args,ref,e,first):
    Q,p,A,l,h=args
    eps=10.**(-e)
    ctrl=scqpth_control(eps_abs=eps,eps_rel=eps)
    t=clock()
    s=scqpth_solve(Q,p,A,l,h,ctrl)
    ft=clock()-t
    base=s['x'],s['z'],s['y']
    it=s['iter']+1
    conv=s['is_optimal'].astype(int)
    del s
    t=clock()
    X,Z,Y,status=polish(Q,p,l,h,*base)
    cost=clock()-t
    meta={'iterations':it,'base_forward':ft,'polish_time':cost,'kkt_forward':ft+cost}
    results={}
    for key in (['kkt','base'] if first else ['base','kkt']):
        triple=base if key=='base' else (X,Z,Y)
        t=clock()
        grads=original_backward(*args,*triple)
        meta[key+'_backward']=clock()-t
        meta[key+'_total']=meta[key+'_forward']+meta[key+'_backward']
        results[key]=evaluate(args,triple,grads,ref)
        del grads
    return meta,results,status,conv

def run(n,mode,seed):
    path=path_for(n,mode,seed)
    with np.load(path) as f:
        ref=[torch.from_numpy(f[k]).unsqueeze(2) for k in ('x','y','dp')]
        stats=f['stats']
    args=data(n,mode,seed)
    rows=[]
    for e in (3,5):
        meta,results,status,conv=trial(args,ref,e,seed%2==1)
        for j,(reason,count) in enumerate(status):
            row=dict(mode=mode,n=n,exp=e,seed=seed,sample=j,converged=conv[j],rounds=count,status=reason,
                     ref_tol=stats[j,0],ref_station=stats[j,2],ref_violation=stats[j,3],ref_pg=stats[j,4],ref_margin=stats[j,5],**meta)
            for m,values in results.items():
                row.update({m+'_'+k:v[j] for k,v in values.items()})
            rows.append(row)
        print(time.strftime('%H:%M:%S'),n,mode,seed,e,'accepted',sum(k=='accepted' for k,_ in status),'steps',meta['iterations'],'time',round(meta['base_forward'],4),round(meta['polish_time'],4),flush=True)
    return rows

if __name__=='__main__':
    (here/'parts').mkdir(exist_ok=True)
    print(time.ctime(),torch.__version__,torch.get_num_threads())
    run(10,'script',0)
    for n in sizes:
        for mode in ['script','paper']:
            for seed in range(10):
                path=here/'parts'/f'{n}-{mode}-{seed}.csv'
                if path.exists():
                    with path.open(newline='') as f:
                        saved=list(csv.DictReader(f))
                    if len(saved)==64 and all((r.get("mode"),r.get("n"),r.get("seed"),r.get("exp"),r.get("sample"))==(mode,str(n),str(seed),str(3 if i<32 else 5),str(i%32)) and r.get("kkt_dQ_rel") is not None for i,r in enumerate(saved)):
                        continue
                rows=run(n,mode,seed)
                tmp=path.with_suffix('.tmp')
                write_rows(tmp,rows)
                tmp.replace(path)
    print(time.ctime(),'DONE')
