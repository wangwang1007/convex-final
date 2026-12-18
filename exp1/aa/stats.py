"""Summaries and paired bootstrap intervals. Run after the benchmark."""
from pathlib import Path
import numpy as np
import pandas as pd
here=Path(__file__).resolve().parent
d=pd.read_csv(here/'paired.csv')
sizes=[10,25,50,100,250,500,740,1000]
assert len(d)==320 and not d.isna().any().any()
assert set(d.n)==set(sizes) and set(d.exp)=={3,5}
assert not d.duplicated(['mode','exp','n','seed']).any()
for method in ['base_','aa_']:
    assert np.allclose(d[method+'total'],d[method+'forward']+d[method+'backward'])
    assert (d[method+'rejected']<=d[method+'attempts']).all()
    assert ((d[method+'converged']==32)==(d[method+'residual_ratio']<1)).all()
rng=np.random.default_rng(615)
summ=[]
for (mode,exp,n),g in d.groupby(['mode','exp','n'],sort=False):
    assert sorted(g.seed)==list(range(10))
    row=dict(mode=mode,exp=exp,n=n)
    for k in g.columns[5:]:
        row[k]=g[k].median()
    idx=rng.integers(0,10,size=(10000,10))
    for k in ['iterations','forward','backward','total']:
        x,y=[g[p+k].to_numpy() for p in ['base_','aa_']]
        ratio=np.median(x)/np.median(y)
        row[k+'_speedup']=ratio
        row[k+'_wins']=int((x>y).sum())
        row[k+'_paired_median']=np.median(x/y)
        boot=np.median(x[idx],axis=1)/np.median(y[idx],axis=1)
        row[k+'_lo'],row[k+'_hi']=np.quantile(boot,[.025,.975])
    row['iter_saved_pct']=100*(1-row['aa_iterations']/row['base_iterations'])
    row['accepted_pct']=100*(1-g.aa_rejected.sum()/g.aa_attempts.sum()) if g.aa_attempts.sum() else np.nan
    for p in ['base_','aa_']:
        row[p+'success_count']=g[p+'converged'].sum()
        row[p+'max_ratio']=g[p+'residual_ratio'].max()
    summ.append(row)
s=pd.DataFrame(summ).sort_values(['mode','exp','n'],ascending=[False,True,True])
s.to_csv(here/'summary.csv',index=False)
for (mode,e),g in s.groupby(['mode','exp']):
    print(mode,e)
    print(g[['n','base_iterations','aa_iterations','forward_speedup','forward_lo','forward_hi','total_speedup','aa_success_count']].round(3).to_string(index=False))
for m in ['iterations','forward','total']:
    print(m,'faster groups',sum(s[m+'_speedup']>1),'paired wins',s[m+'_wins'].sum(),'CI above 1',sum(s[m+'_lo']>1),'below',sum(s[m+'_hi']<1))
for p in ['base_','aa_']:
    print(p,'converged',d[p+'converged'].sum(),'infeas',d[p+'infeasible'].sum(),'max ratio',d[p+'residual_ratio'].max(),'seconds',d[p+'total'].sum())
print('Accepted fraction',1-d.aa_rejected.sum()/d.aa_attempts.sum())
print(d[['aa_x_relative_diff','aa_dp_relative_diff']].describe())
