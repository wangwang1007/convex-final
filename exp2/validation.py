"""Rebuild and cross-check the validation tables using only saved observation files."""

if __name__ == "__main__" and not __package__:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from exp2.summarize import load,write
import numpy as np
import pandas as pd


def factorial():
    for tag in ("nominal","equal"):
        df=load("factor_"+tag)
        keys=["n","m","target","seed","group"]
        assert len(df)==960 and df.finite.eq(1).all() and df.converged.eq(32).all()
        assert df.groupby(keys).order.nunique().eq(4).all()
        assert df.groupby(keys).rep.nunique().eq(4).all()
        assert df.groupby(keys).steps.nunique().eq(1).all()
        z=df.groupby(keys).median(numeric_only=True)
        for pair in (("G0","G1"),("G2","G3")):
            for col in ("x_rel","dp_rel","dQ_rel","steps","passed"):
                pairwise=z[col].unstack()
                np.testing.assert_allclose(pairwise[pair[0]],pairwise[pair[1]],atol=1e-8,rtol=1e-7)
        overall=z.groupby(["target","group"])[["forward","backward","total","steps","refactors","passed"]].sum()
        write("factor_"+tag+"_summary",overall.reset_index())
        cells=z.groupby(["n","m","target","group"]).agg(exp=("exp","first"),median=("total","median"),
                     passed=("passed","sum"),refactors=("refactors","sum")).unstack()
        base=cells["median"]
        q=cells.passed.eq(5).all(axis=1)
        tbl=base.copy()
        tbl["joint_pass"]=q.astype(int)
        tbl["local_over_batch"]=base.G3/base.G0
        write("factor_"+tag+"_cells",tbl.reset_index())
        print(tag,overall.round(4).to_string())
        if tag=="equal":
            print("Matched",q.sum(),"G3 wins",(base.G3[q]<base.G0[q]).sum(),
                  "median G3/G0",tbl.local_over_batch[q].median())


def ranks():
    df=load("rank_cases")
    assert len(df)==4896 and not df.duplicated(["n","m","seed","loss","index","method"]).any()
    assert df.kkt.max()<1e-6
    df["split"]=np.select([df.seed<30,df.n==250,df.loss=='random'],["discovery","large","random"],default="test")
    df["stratum"]=np.where(df["rank"]<df.n,"deficient","full")
    rows=[]
    for key,s in df.groupby(["split","stratum","method"]):
        r=s[s.valid==1]
        row=dict(zip(["split","stratum","method"],key))
        row.update(total=len(s),valid=len(r),match=int(r.match.sum()),zero_cols=int((r.zero_cols>0).sum()),
                   dp_median=np.median(r.dp_abs/np.maximum(r.dp_norm,1e-12)),
                   dp_squared=np.sum(np.square(r.dp_abs)))
        for name in ("x","dp","dQ","dA","dl","du","oracle_dp"):
            norm=("dp" if name=="oracle_dp" else name)+"_norm"
            row[name+"_pooled"]=np.linalg.norm(r[name+"_abs"])/max(np.linalg.norm(r[norm]),1e-12)
        rows.append(row)
    write("rank_summary",pd.DataFrame(rows))
    print("rank cases",df.groupby(["split","method"]).valid.sum().to_dict())
    fd=load("vjp_fd")
    assert len(fd)==120 and fd.stable.sum()>=110
    for name in ("compact","direct","verified"):
        assert fd[fd.stable==1][name+"_error"].max()<1e-5
    print("Stable FD",int(fd.stable.sum()),fd[fd.stable==1].filter(like="_error").max().to_dict())
    ce=load("counterexample")
    assert abs(ce.query("delta==0 and method=='original'").dp2.item())<1e-10
    assert ce[ce.method.isin(["compact","direct"])].error.max()<1e-9
    t=load("rank_timing")
    assert len(t)==459 and t.seconds.gt(0).all()
    t=t[(t.seed>=30)&(t.loss=="ones")&(t.n<=100)]
    r=t.groupby(["n","m","seed","method"]).seconds.median().groupby(level="method").sum()
    write("backward_sum",r.reset_index())


def comparison():
    c=load("confirmation")
    assert len(c)==510 and not c.duplicated(["n","m","exp","seed","method"]).any()
    assert c.finite.eq(1).all() and c.converged.dropna().eq(32).all()
    base=c[c.method.str.startswith("local-")]
    for _,a in base.groupby(["n","m","exp","seed"]):
        np.testing.assert_allclose(a.x_rel,a.x_rel.iloc[0],atol=1e-12)
    c["panel"]=np.where(c.n==250,"large","test")
    s=c.groupby(["panel","exp","method"]).agg(
        batches=("seed","count"),total=("total","sum"),forward=("forward","sum"),
        backward=("backward","sum"),x_rel=("x_rel","median"),dp_rel=("dp_rel","median"),
        dQ_rel=("dQ_rel","median"),worst_dp=("dp_rel","max"),
        large_dp=("dp_rel",lambda v:(v>1e-5).sum()))
    write("confirmation_summary",s.reset_index())
    print("Unverified local compact",s.loc[("test",3,"local-compact")].to_dict())


def tested():
    d=load("tested")
    assert len(d)==180 and not d.duplicated(["split","n","m","seed","method"]).any()
    assert set(d.query("split=='test'").seed)==set(range(50,55))
    assert set(d.query("split=='diagnosis'").seed)==set(range(30,35))
    assert np.array_equal(d.passed==1,(d.worst<=1e-5)&(d.finite==1))
    v=d[d.method.str.startswith("verified")&(d.finite==1)]
    assert (v.certified==32).all() and v.max_residual.max()<=1e-9
    s=d.groupby(["split","method"]).agg(
        batches=("seed","count"),returned=("finite","sum"),passed=("passed","sum"),
        total=("total","sum"),forward=("forward","sum"),backward=("backward","sum"),
        retry_batches=("retried",lambda x:(x>0).sum()),retried=("retried","sum"),
        worst=("worst","max"),dp_max=("dp_rel","max"),dQ_max=("dQ_rel","max"),
        x_rel=("x_rel","median"),dp_rel=("dp_rel","median"),dQ_rel=("dQ_rel","median"))
    write("tested_summary",s.reset_index())
    print(s.to_string())
    t=d[d.split=="test"].groupby(["n","m","method"]).agg(count=("passed","sum"),wall=("total","median")).unstack()
    comparisons=[]
    for b in ("SCQPTH","G0-t2-rescaled","G3-t2-rescaled","verified-batch"):
        a="verified-local"
        ok=(t["count"][a]==5)&(t["count"][b]==5)
        ratio=t["wall"][b]/t["wall"][a]
        for (n,m),r in ratio.items():
            comparisons.append(dict(n=n,m=m,baseline=b,local_pass=t["count"].loc[(n,m),a],
                               baseline_pass=t["count"].loc[(n,m),b],
                               speedup=r if ok.loc[(n,m)] else None))
    write("tested_pairs",pd.DataFrame(comparisons))


if __name__=="__main__":
    factorial()
    ranks()
    comparison()
    tested()
    print("Validation checks passed.")
