from pathlib import Path
import pandas as pd
import numpy as np
here=Path(__file__).resolve().parent
samples=pd.concat([pd.read_csv(p) for p in sorted((here/'parts').glob('*.csv'))],ignore_index=True)
keys=['mode','exp','n','seed']
d=samples.sort_values(keys+['sample']).reset_index(drop=True)
assert len(d)==10240 and not d.duplicated(keys+['sample']).any()
assert (d.groupby(keys).size()==32).all() and (d.groupby(keys[:3]).size()==320).all()
assert (d.ref_pg<1e-8).all()
# Acceptance uses per-instance matvec. Batched re-evaluation can differ in FP64.
assert (d.loc[d.status=='accepted','kkt_pg']<=1e-9).all()
assert (d.loc[d.status!='accepted','kkt_pg']==d.loc[d.status!='accepted','base_pg']).all()
diff=d.kkt_pg-d.base_pg
print('Recomputed PG increases >1e-13:',(diff>1e-13).sum(),'max',diff.max())
assert d.notna().all().all()
assert (d.loc[d.status!='accepted','base_dp_err']==d.loc[d.status!='accepted','kkt_dp_err']).all()
timecols=['iterations','base_forward','polish_time','kkt_forward','base_backward','kkt_backward','base_total','kkt_total']
d.to_csv(here/'samples.csv',index=False)
rows=[]
for key,g in d.groupby(keys):
    row=dict(zip(keys,key))
    row.update(g[timecols].iloc[0].to_dict())
    row.update(accepted=(g.status=='accepted').sum(),converged=g.converged.sum(),overhead_pct=100*row['polish_time']/row['base_forward'])
    for method in ['base_','kkt_']:
        for k in ('x','dp','dQ'):
            a,b=g[method+k+'_err'],g[method+k+'_norm']
            row[method+k+'_rel']=np.linalg.norm(a)/np.linalg.norm(b)
        for k in ('pg','station','violation','obj_feas_abs'):
            row[method+k+'_max']=g[method+k].max()
        row[method+'mask_miss']=(g[method+'mask_wrong']>0).sum()
    rows.append(row)
b=pd.DataFrame(rows)
b.to_csv(here/'batches.csv',index=False)
def summarize(g,t):
    row={'samples':len(g),'batches':len(t),'accepted':(g.status=='accepted').sum(),
         'round1':((g.status=='accepted')&(g.rounds==1)).sum(),
         'fallback':(g.status!='accepted').sum(),'converged':g.converged.sum(),
         'accept_pct':100*(g.status=='accepted').mean(),
         'extra_pct':100*t.polish_time.sum()/t.base_forward.sum()}
    row.update(t[timecols].median().to_dict())
    for m in ('base_','kkt_'):
        row[m+'miss']=(g[m+'mask_wrong']>0).sum()
        row[m+'mask_wrong']=g[m+'mask_wrong'].sum()
        for k in ('x_rel','dp_rel','dQ_rel','pg','station','violation','obj_abs','obj_feas_abs','dp_err','dQ_err'):
            a=g[m+k]
            for suffix,fn in [('median',a.median),('p95',lambda:a.quantile(.95)),('max',a.max)]:
                row[m+k+'_'+suffix]=fn()
        for k in ('x','dp','dQ'):
            row[m+k+'_pooled']=np.linalg.norm(g[m+k+'_err'])/np.linalg.norm(g[m+k+'_norm'])
            row[m+k+'_batch_median']=t[m+k+'_rel'].median()
            row[m+k+'_batch_max']=t[m+k+'_rel'].max()
    for k in ('x','dp','dQ'):
        before=g['base_'+k+'_err']
        after=g['kkt_'+k+'_err']
        row[k+'_lower']=(after<before).sum()
        row[k+'_equal']=(after==before).sum()
        row[k+'_higher']=(after>before).sum()
    return row
for cols,name in [(keys[:3],'summary'),(keys[:2],'groups'),(['exp'],'tolerances')]:
    records=[]
    for key,g in d.groupby(cols):
        filt=key if isinstance(key,tuple) else (key,)
        ident=dict(zip(cols,filt))
        t=b.loc[(b[cols]==pd.Series(ident)).all(axis=1)]
        records.append({**ident,**summarize(g,t)})
    pd.DataFrame(records).to_csv(here/(name+'.csv'),index=False)
allrow=summarize(d,b)
pd.DataFrame([allrow]).to_csv(here/'overall.csv',index=False)
print('Counts',d.status.value_counts().to_dict(),d.converged.sum(),(d.base_dp_norm==0).sum())
print('Reference ranges',d.ref_tol.value_counts(),d.ref_margin.min(),d.ref_pg.max(),d.ref_station.max())
print('Costs',b[timecols].sum().to_dict())
print('Fallback',d[d.status!='accepted'].groupby('status').base_pg.max())
for f in ['overall','tolerances','groups']:
    tab=pd.read_csv(here/(f+'.csv'))
    for _,r in tab.iterrows():
        print(r.get('mode','all'),r.get('exp','all'),int(r['accepted']),round(r.extra_pct,2),'mask',r.base_miss,r.kkt_miss)
        for k in ['x_pooled','dp_pooled','dQ_pooled','x_rel_median','dp_rel_median','dQ_rel_median','pg_max','dp_rel_max']:
            print(k,'%.4g %.4g'%(r['base_'+k],r['kkt_'+k]))
