"""Check the delivered study design and print the numbers quoted in the report."""

if __name__ == "__main__" and not __package__:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from exp2.summarize import load, c
import numpy as np
import pandas as pd


def check_panel(name, nrows, seeds, methods, group="exp"):
    df = load(name)
    assert len(df)==nrows, (name,len(df),nrows)
    assert set(df.seed)==set(seeds)
    assert df.finite.eq(1).all() and (df.total>0).all()
    assert not df.duplicated(["n","m",group,"solver","seed"]).any()
    assert df.groupby(["n","m",group,"seed"]).size().eq(methods).all()
    assert df.groupby(["n","m",group,"solver"]).size().eq(len(seeds)).all()
    assert (df.ref_kkt<=1e-6).all()
    np.testing.assert_allclose(df.forward+df.backward,df.total)
    return df


def main():
    coverage = load("coverage")
    assert len(coverage)==880
    raw = load("raw")
    assert not raw.duplicated(["n","m","exp","seed","solver"]).any()
    assert len(raw[raw.n<=250])==600 and raw[raw.n<=250].finite.eq(1).all()
    assert coverage.status.eq("ok").sum()==len(raw[(raw.finite==1)&(raw.n!=750)])
    print("Paper grid",coverage.status.value_counts().to_dict())
    for name, count, m in [("ablation",360,6),("cross",160,4),
                           ("mechanism",210,7),("active",90,3)]:
        check_panel(name,count,range(10,15),m)
    for prefix,seeds,methods in [("",range(10,15),6),("new_",range(20,25),4)]:
        tests = check_panel(prefix+"equal",240,seeds,methods,"target")
        assert np.array_equal(tests.worst <= np.power(10.,-tests.target), tests.passed==1)
        assert set(load(prefix+"calibration").seed)=={0,1}
        key = ["n","m","solver","target"]
        selected = load(prefix+"selection")
        check = tests.merge(selected,on=key,validate="many_to_one")
        assert len(check)==len(tests) and (check.exp_x==check.exp_y).all()
    h = check_panel("holdout",360,range(20,25),6)
    from exp2.ablation.study import SETS
    for r in h.itertuples():
        slot = SETS["holdout"].index(r.solver)
        assert r.order == (slot - r.seed - r.m//r.n - r.exp) % 8
    large = check_panel("larger",18,range(20,23),3)
    assert large.converged.dropna().eq(32).all()
    assert h.stable.eq(32).all() and h.converged.dropna().eq(32).all()
    assert h.infeasible.dropna().eq(0).all()
    keys = ["n","m","seed","exp"]
    for col in ("x_rel","worst","dp_rel","dQ_rel"):
        v = h.pivot(index=keys,columns="solver",values=col)
        np.testing.assert_allclose(v.G0,v.SCQPTH,atol=1e-9,rtol=1e-8)
    checks = load("checks")
    events = checks[(checks.group=="G0")&(checks.trigger==1)]
    assert len(events)==92 and (events.stop_trigger==events.crossed).all()
    demo = load("intervention")
    assert demo[demo.group=="G2"].distance.max()<1e-9
    for col in ("primal","rho","dual","x0"):
        v=demo.pivot(index=["seed","group","steps"],columns="peers",values=col)
        np.testing.assert_allclose(v.peers,v.reverse,atol=1e-10)
    fd = load("finite_difference")
    assert len(fd)==32 and fd.stable.eq(1).all() and fd.error.max()<1e-4
    normalized=load("scaling")
    for name in ("canonical-G0","canonical-G3"):
        rows=normalized[normalized.solver==name]
        for col in ("steps","dp_rel","dQ_rel","x_rel"):
            p=rows.pivot(index=["n","m","seed"],columns="spread",values=col)
            np.testing.assert_allclose(p[0],p[3],atol=1e-7,rtol=1e-6)
    candidate="G3-t2-rescaled"
    paired=load("new_paired")
    qualified=paired[paired.solver==candidate].speedup_if_all.dropna()
    print("Qualified pairs",len(qualified), "min/median/max",qualified.min(),qualified.median(),qualified.max())
    print(load("new_equal").groupby(["target","solver"]).passed.sum())
    effects=[]
    for exp in (3,5):
        part=h[h.exp==exp]
        times=part.pivot(index=keys,columns="solver",values="total")
        totals=times.sum()
        steps=part.groupby("solver").steps.sum()
        print("exp",exp,"steps reduction vs G0",1-steps[candidate]/steps["G0"])
        for name in ("SCQPTH","G0","fixed","G0-t2-rescaled","live-t2-rescaled"):
            ratio=1-totals[candidate]/totals[name]
            wins=int((times[candidate]<times[name]).sum())
            effects.append(dict(exp=exp,baseline=name,batches=len(times),faster=wins,
                                reduction=ratio,median_speedup=(times[name]/times[candidate]).median()))
            print(name,round(ratio*100,2),"% reduction, faster in",wins)
    c.save_rows(c.ROOT / "ablation/effects.csv",effects)
    print("Numerical and coverage checks passed.")


if __name__=="__main__":
    main()
