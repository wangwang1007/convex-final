"""Aggregate sample errors by pooled norms, and time by medians of paired batches."""
from pathlib import Path
from itertools import product
import pandas as pd
import numpy as np
here=Path(__file__).resolve().parent
sizes=[10,25,50,100,250,500,740,1000]
methods=['SCQPTH','LQP','QPTH','Cvxpylayers','AA-KKT']
K=['mode','exp','n']
B=K+['seed']
S=B+['sample']
times=['forward','backward','total']
err=['x','dp','dQ']
def metrics(g):
    d={'sample_count':len(g)}
    for var in err:
        d[var+'_rel']=np.linalg.norm(g[var+'_err'])/np.linalg.norm(g[var+'_norm'])
        v=g[var+'_rel']
        d.update({var+'_median':v.median(),var+'_p95':v.quantile(.95),var+'_max':v.max()})
    for v in ('pg','violation','obj_feas_abs'):
        d[v+'_max']=g[v].max()
        d[v+'_median']=g[v].median()
    return d

def read():
    paths=sorted((here/'parts').glob('*.csv'))
    assert len(paths)==1520,len(paths)
    d=pd.concat([pd.read_csv(p,float_precision='round_trip',keep_default_na=False) for p in paths],ignore_index=True)
    d=d.sort_values(S+['method']).reset_index(drop=True)
    d['steps']=pd.to_numeric(d.steps.replace('',np.nan))
    expect={k for k in product(['script','paper'],[3,5],sizes,range(10),methods) if k[-1]!='Cvxpylayers' or k[2]<=500}
    assert len(d)==48640 and not d.duplicated(S+['method']).any()
    assert set(d['sample'])==set(range(32))
    assert set(d.groupby(B+['method']).groups)==expect
    assert np.isfinite(d.drop(columns='steps').select_dtypes('number')).all().all()
    assert d.groupby(S)[['x_norm','dp_norm','dQ_norm']].nunique().max().max()==1
    assert (d.groupby(B+['method'])[times].nunique()==1).all().all()
    assert np.allclose(d.forward+d.backward,d.total) and (d[times]>0).all().all()
    assert d.loc[d.method.isin(['SCQPTH','LQP','AA-KKT']),'steps'].notna().all()
    return d

def batch_table(d):
    out=[]
    for ids,g in d.groupby(B+['method']):
        r=g.iloc[0][B+['method','position','steps','warnings','stdout']+times].to_dict()
        assert len(g)==32
        out.append({**r,**metrics(g)})
    return pd.DataFrame(out)

def summarize(d,b,cols):
    rows=[]
    for ix,g in d.groupby(cols+['method'] if cols else 'method'):
        row=dict(zip(cols+['method'],ix if isinstance(ix,tuple) else (ix,)))
        f=b.loc[(b[list(row)]==pd.Series(row)).all(axis=1)]
        assert len(f)*32==len(g)
        row.update(batches=len(f),steps=f.steps.median() if f.steps.notna().any() else np.nan,
                   cap_batches=(f.steps==10000).sum() if f.steps.notna().any() else np.nan,
                   warning_batches=((f.warnings!='')|(f.stdout!='')).sum())
        for k in times:
            row[k]=f[k].median()
            row[k+'_sum']=f[k].sum()
        row.update(metrics(g))
        rows.append(row)
    return pd.DataFrame(rows)

def comparisons(b,s):
    rng=np.random.default_rng(27182)
    rows=[]
    for ids,g in b.groupby(K):
        ix=rng.integers(0,10,(10000,10))
        sub=s[(s[K]==pd.Series(dict(zip(K,ids)))).all(axis=1)].set_index('method')
        a=g[g.method=='AA-KKT'].sort_values('seed')
        for m in methods[:-1]:
            if m not in sub.index:continue
            z=g[g.method==m].sort_values('seed')
            row=dict(zip(K,ids))
            row['baseline']=m
            for v in times:
                x,y=z[v].to_numpy(),a[v].to_numpy()
                row[v+'_speedup']=np.median(x)/np.median(y)
                row[v+'_wins']=int((x>y).sum())
                row[v+'_lo'],row[v+'_hi']=np.quantile(np.median(x[ix],axis=1)/np.median(y[ix],axis=1),[.025,.975])
            for v in err:
                k=v+'_rel'
                row[v+'_ratio']=sub.loc[m,k]/sub.loc['AA-KKT',k]
            row['all_errors_lower']=int(all(row[v+'_ratio']>1 for v in err))
            row['faster_and_all_lower']=int(row['total_speedup']>1 and row['all_errors_lower'])
            rows.append(row)
    return pd.DataFrame(rows)

def audit(d,b):
    old=here.parent/'joint'/'batches.csv'
    if old.exists():
        hist=pd.read_csv(old,float_precision='round_trip')
        for m in ['SCQPTH','AA-KKT']:
            f=b[b.method==m].merge(hist[hist.method==m],on=B,suffixes=('','_old'),validate='one_to_one')
            print(m,'matching iteration counts',sum(f.steps==f.iterations),'of',len(f))
            for k in ['x_rel','dp_rel','dQ_rel']:
                print(m,k,'max abs deviation from ablation',abs(f[k]-f[k+'_old']).max())
    print('LQP reached 10000 steps',sum(b[b.method=='LQP'].steps==10000))
    print('warnings',b.loc[(b.warnings!='')|(b.stdout!=''),'method'].value_counts().to_dict())
    print('finite samples',len(d),'batches',len(b))

def main():
    d=read()
    b=batch_table(d)
    s=summarize(d,b,K)
    s['total_rank']=s.groupby(K).total.rank()
    for v in err:s[v+'_rank']=s.groupby(K)[v+'_rel'].rank()
    c=comparisons(b,s)
    assert len(s)==152 and len(c)==120
    small=d[d.n<=500]
    whole=d[d.method!='Cvxpylayers']
    outputs={'samples':d,'batches':b,'summary':s,'comparisons':c,'groups':summarize(d,b,['mode','exp']),
             'groups500':summarize(small,b[b.n<=500],['mode','exp']),'common500':summarize(small,b[b.n<=500],[]),'full':summarize(whole,b[b.method!='Cvxpylayers'],[])}
    for name,t in outputs.items():t.to_csv(here/(name+'.csv'),index=False)
    audit(d,b)
    for name in ('full','common500'):
        print(name,outputs[name][['method','total_sum','x_rel','dp_rel','dQ_rel','pg_max']].to_string(index=False))
    for m,a in c.groupby('baseline'):
        print(m,'settings',len(a),'faster',sum(a.total_speedup>1),'CI above/below',sum(a.total_lo>1),sum(a.total_hi<1),
               'lower errors',*[sum(a[v+'_ratio']>1) for v in err],'faster and lower',a.faster_and_all_lower.sum())
    print('fastest',s[s.total_rank==1].method.value_counts().to_dict())
if __name__=='__main__':main()


