"""Aggregate all four variants over exactly the same problems."""
import pandas as pd
import numpy as np
from pathlib import Path
from itertools import product
here=Path(__file__).resolve().parent
keys=['mode','exp','n','seed']
methods=['SCQPTH','AA','KKT','AA-KKT']
sizes=[10,25,50,100,250,500,740,1000]
d=pd.concat([pd.read_csv(p,float_precision='round_trip') for p in sorted((here/'parts').glob('*.csv'))],ignore_index=True)
d=d.sort_values(keys+['method','sample'])
assert np.isfinite(d.select_dtypes('number')).all().all()
assert set(d.groupby(keys+['method']).groups)==set(product(('paper','script'),(3,5),sizes,range(10),methods))
assert len(d)==40960 and not d.duplicated(keys+['method','sample']).any()
assert set(d['sample'])==set(range(32))
assert np.allclose(d.total,d.forward+d.backward)
assert np.allclose(d.forward,d.admm+d.polish)
assert (d.loc[d.status=='accepted','pg']<=1e-9).all()
assert d.groupby(keys+['sample'])[['x_norm','dp_norm','dQ_norm']].nunique().max().max()==1
for pre,post in [('SCQPTH','KKT'),('AA','AA-KKT')]:
    a=d[d.method==pre].reset_index(drop=True)
    b=d[d.method==post].reset_index(drop=True)
    assert (a.admm==b.admm).all() and (a.iterations==b.iterations).all()
    for k in ('x_err','dp_err','dQ_err'):
        assert (a.loc[b.status!='accepted',k]==b.loc[b.status!='accepted',k]).all()
d.to_csv(here/'samples.csv',index=False)
timing=['iterations','admm','polish','forward','backward','total']
def metrics(g):
    result=dict(N=len(g),accepted=int((g.status=='accepted').sum()),one_round=int(((g.status=='accepted')&(g.rounds==1)).sum()),
        fallback=int((~g.status.isin(['none','accepted'])).sum()),mask_misses=int((g.mask_wrong>0).sum()),wrong_coordinates=g.mask_wrong.sum())
    for k in ('x','dp','dQ'):
        result[k+'_rel']=np.linalg.norm(g[k+'_err'])/np.linalg.norm(g[k+'_norm'])
        result[k+'_median']=g[k+'_rel'].median()
        result[k+'_p95']=g[k+'_rel'].quantile(.95)
        result[k+'_max']=g[k+'_rel'].max()
    for k in ('pg','station','violation','obj_feas_abs','obj_abs'):
        result[k+'_max']=g[k].max()
        result[k+'_median']=g[k].median()
    return result
batch=[]
for ids,g in d.groupby(keys+['method']):
    row=dict(zip(keys+['method'],ids))
    row.update(g.iloc[0][timing+['refactors','attempts','rejected','converged','infeasible','backward_order']].to_dict())
    batch.append({**row,**metrics(g)})
t=pd.DataFrame(batch)
t.to_csv(here/'batches.csv',index=False)
# Compare iteration counts and accuracy to previous fixed-seed runs. Do not reuse previous timings.
oldaa=here.parent/'aa'/'paired.csv'
oldkkt=here.parent/'kkt'/'batches.csv'
if oldaa.exists() and oldkkt.exists():
    for m,origin in [('SCQPTH','base'),('AA','aa')]:
        g=t[t.method==m].merge(pd.read_csv(oldaa),on=keys,validate='one_to_one')
        print('Matched previous iteration counts',m,len(g),sum(g.iterations==g[origin+'_iterations']))
    for m,origin in [('SCQPTH','base'),('KKT','kkt')]:
        g=t[t.method==m].merge(pd.read_csv(oldkkt),on=keys,validate='one_to_one')
        print('Max absolute difference vs previous batch error',m,[(k,abs(g[k+'_rel']-g[origin+'_'+k+'_rel']).max()) for k in ('x','dp','dQ')])
for cols,stem in [(['mode','exp','n'],'summary'),(['mode','exp'],'groups'),(['exp'],'tolerances'),([],'overall')]:
    records=[]
    for ix,g in d.groupby(cols+['method'] if cols else 'method'):
        row=dict(zip(cols+['method'],ix if isinstance(ix,tuple) else (ix,)))
        b=t.loc[(t[list(row)]==pd.Series(row)).all(axis=1)]
        row.update(b[timing].median().to_dict())
        row.update({k+'_sum':b[k].sum() for k in timing})
        row.update(converged=b.converged.sum(),infeasible=b.infeasible.sum(),batches=len(b),overhead_pct=100*b.polish.sum()/b.admm.sum(),
                   attempts=b.attempts.sum(),rejected=b.rejected.sum())
        records.append({**row,**metrics(g)})
    s=pd.DataFrame(records)
    s.to_csv(here/(stem+'.csv'),index=False)
    if stem in ('overall','tolerances','groups'):
        print(s[cols+['method','x_rel','dp_rel','dQ_rel','mask_misses','accepted','pg_max','converged','forward_sum','total_sum']].to_string(index=False))
rng=np.random.default_rng(1729)
comparisons=[]
for ids,g in t.groupby(keys[:3]):
    idx=rng.integers(0,10,size=(10000,10))
    for m in methods[:3]:
        a=g[g.method==m].sort_values('seed')
        b=g[g.method=='AA-KKT'].sort_values('seed')
        r=dict(zip(keys[:3],ids))
        r.update(baseline=m)
        for k in ('iterations','forward','backward','total'):
            x,y=a[k].to_numpy(),b[k].to_numpy()
            r[k+'_speedup']=np.median(x)/np.median(y)
            r[k+'_wins']=int((x>y).sum())
            r[k+'_lo'],r[k+'_hi']=np.quantile(np.median(x[idx],axis=1)/np.median(y[idx],axis=1),[.025,.975])
        comparisons.append(r)
c=pd.DataFrame(comparisons)
c.to_csv(here/'comparisons.csv',index=False)
for m,g in c.groupby('baseline'):
    for k in ['iterations','forward','total']:
        print(m,k,'faster',int((g[k+'_speedup']>1).sum()),'CI above 1',int((g[k+'_lo']>1).sum()),'CI below 1',int((g[k+'_hi']<1).sum()),'paired wins',int(g[k+'_wins'].sum()))
print('joint status',d[d.method=='AA-KKT'].status.value_counts().to_dict())
print('verified',len(t),'batches',len(d),'records')
