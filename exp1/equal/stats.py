"""Validate reference and timing records, then summarize at preselected thresholds."""
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
here=Path(__file__).resolve().parent
names=['SCQPTH','LQP','QPTH','Cvxpylayers','AA-KKT']
dims=[100,250,500]
modes=['script','paper']
keys=['mode','target','n']
gr=keys+['method']
actual=['mode','n','method','exp']
seeds=list(range(10,15))
times=['forward','backward','total']
def read(f):
    return pd.read_csv(f,float_precision='round_trip',keep_default_na=False)
def save(t,name):t.to_csv(here/(name+'.csv'),index=False,float_format='%.16g')
def metrics(g):
    a={}
    for k in ['x','dp','dQ']:
        a[k+'_rel']=np.linalg.norm(g[k+'_err'])/np.linalg.norm(g[k+'_norm'])
        for stat,fn in [('max','max'),('median','median')]:a[k+'_'+stat]=getattr(g[k+'_rel'],fn)()
    for k in ['pg','violation','obj_feas_abs']:a[k+'_max']=g[k].max()
    return a
def main():
    sel=read(here/'selection.csv')
    cal=read(here/'calibration.csv')
    assert set(map(tuple,sel[gr].values))==set(product(modes,[3,5],dims,names)) and len(sel)==60
    assert set(cal.seed)=={0,1} and not cal.duplicated(actual+['seed']).any()
    for (m,n,k),g in cal.groupby(['mode','n','method']):
        assert (g.groupby('exp').size()==2).all()
        worst=g.groupby('exp').x_max.max().sort_index()
        assert list(worst.index)==list(range(3,max(worst.index)+1))
        for goal in [3,5]:
            r=sel[(sel['mode']==m)&(sel.n==n)&(sel.method==k)&(sel.target==goal)].iloc[0]
            ok=worst[worst<=10.**-goal]
            assert r.exp==(ok.index[0] if len(ok) else worst.idxmin())
            assert r.cal_pass==bool(len(ok)) and r.cal_x_max==worst.loc[r.exp]
    allrows=pd.concat([read(f) for f in sorted((here/'parts').glob('*.csv'))],ignore_index=True)
    akeys=actual+['seed']
    expected={(*k,i) for k in map(tuple,sel[actual].values) for i in seeds}
    assert set(allrows.groupby(akeys).groups)==expected and len(allrows)==32*len(expected)
    assert set(allrows['sample'])==set(range(32)) and not allrows.duplicated(akeys+['sample']).any()
    assert np.isfinite(allrows.select_dtypes('number')).all().all()
    assert np.allclose(allrows.total,allrows.forward+allrows.backward)
    assert (allrows[times]>0).all().all() and allrows.groupby(akeys)[times].nunique().max().max()==1
    d=allrows.merge(sel,on=actual,how='inner').sort_values(gr+['seed','sample'])
    assert len(d)==9600 and not d.duplicated(gr+['seed','sample']).any()
    assert all(str(goal) in str(lab).split('|') for goal,lab in zip(d.target,d.targets))
    assert d.groupby(['mode','n','seed','sample'])[['x_norm','dp_norm','dQ_norm']].nunique().max().max()==1
    ref=[]
    for mode,n,seed in product(modes,dims,seeds):
        with np.load(here/'reference'/f'{n}-{mode}-{seed}.npz') as f:
            assert all(np.isfinite(f[k]).all() for k in ['x','dp','y','stats'])
            ref.append(f['stats'])
            a=d[(d['mode']==mode)&(d.n==n)&(d.seed==seed)&(d.target==3)&(d.method=='AA-KKT')].sort_values('sample')
            assert np.allclose(a.x_norm,np.linalg.norm(f['x'],axis=1),rtol=1e-11,atol=1e-14)
    ref=np.vstack(ref)
    assert ref.shape==(960,6) and ref[:,4].max()<1.e-8
    d['passed']=d.x_rel<=10.**(-d.target)
    batches=[]
    settings=[]
    for _,g in d.groupby(gr+['seed']):
        assert len(g)==32
        base=g.iloc[0][gr+['exp','seed','steps','warnings','stdout','position']+times].to_dict()
        batches.append(dict(**base,passed=int(g.passed.all()),ok_samples=int(g.passed.sum()),**metrics(g)))
    b=pd.DataFrame(batches)
    for ids,g in d.groupby(gr):
        f=b[(b[gr]==pd.Series(dict(zip(gr,ids)))).all(axis=1)]
        assert len(g)==160 and len(f)==5
        row=g.iloc[0][gr+['exp','cal_pass','cal_x_max']].to_dict()
        row.update(ok_samples=int(g.passed.sum()),ok_batches=int(f.passed.sum()),qualified=int(f.passed.all()))
        for t in times:row[t]=f[t].median()
        row['steps_median']=f.steps.astype(float).median() if row['method'] in ['AA-KKT','SCQPTH','LQP'] else np.nan
        row['cap_batches']=int(f.steps.astype(float).eq(10000).sum()) if np.isfinite(row['steps_median']) else np.nan
        row['qualified_time']=row['total'] if row['qualified'] else np.nan
        settings.append(dict(**row,**metrics(g)))
    s=pd.DataFrame(settings)
    s['rank']=s.groupby(keys).qualified_time.rank(method='min')
    rows=[]
    for ids,g in b.groupby(keys):
        sub=s[(s[keys]==pd.Series(dict(zip(keys,ids)))).all(axis=1)].set_index('method')
        a=g[g.method=='AA-KKT'].set_index('seed').sort_index()
        for name in names[:-1]:
            v=g[g.method==name].set_index('seed').sort_index()
            ok=(v.passed==1)&(a.passed==1)
            row=dict(zip(keys,ids))
            row.update(baseline=name,matched=int(ok.sum()),wins_on_matched=int((v.total[ok]>a.total[ok]).sum()))
            for t in times:
                row[t+'_speedup']=v[t].median()/a[t].median() if ok.all() else np.nan
                row[t+'_matched_ratio']=v.loc[ok,t].median()/a.loc[ok,t].median() if ok.any() else np.nan
            for stat,fn in [('min','min'),('max','max')]:
                row['paired_ratio_'+stat]=getattr(v.total/a.total,fn)() if ok.all() else np.nan
            rows.append(row)
    comp=pd.DataFrame(rows)
    save(allrows,'samples')
    save(b,'batches')
    save(s,'summary')
    save(comp,'comparisons')
    print('independent references',len(ref),'max PG',ref[:,4].max(),'distinct timed batches',len(expected),'distinct samples',len(allrows))
    print('formal search and test disjoint, no missing records; tested batches including reused results',len(b))
    print('unique call seconds',allrows.loc[allrows['sample']==0,'total'].sum())
    print('complete setting counts',s.groupby('method').qualified.sum().to_dict())
    print('first place',s[s['rank']==1].method.value_counts().to_dict())
    for m,g in comp.groupby('baseline'):
        print(m,'joint faster',sum(g.total_speedup>1),'of',g.total_speedup.count(),'paired wins',g.wins_on_matched.sum(),'of',g.matched.sum())
    print(s.pivot(index=keys,columns='method',values='qualified_time').round(4).to_string())
    print('passed batches of 5')
    print(s.pivot(index=keys,columns='method',values='ok_batches').to_string())
    print('DONE')
if __name__=='__main__':main()
