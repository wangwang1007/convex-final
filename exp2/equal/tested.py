"""Certified layer validation. Seeds 30..34 diagnose, 50..54 confirm.
All attempted batches stay in the table, including a rejected certificate.
"""

if __name__ == "__main__" and not __package__:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from exp2.common import ROOT, data, measure, torch, records, save_rows
from exp2.gradient.reference import metrics, reference
from exp2.gradient.verified import VerifiedQP, UnstableFace
from exp2.ablation.study import build
import time

D=ROOT/"equal"
names=("SCQPTH","G0-t2-rescaled","G3-t2-rescaled","verified-batch","verified-local")


def run():
    choice={(int(row["n"]),int(row["m"]),row["solver"]):int(row["exp"])
            for row in records(D/"new_selection.csv") if int(row["target"])==5}
    assert len(choice)==24
    rows=records(D/"tested.csv")
    done={(int(r["n"]),int(r["m"]),int(r["seed"])) for r in rows}
    for n in (25,50,100):
        for m in (n,2*n):
            for split in ("diagnosis","test"):
                methods=("verified-local",) if split=="diagnosis" else names
                first=30 if split=="diagnosis" else 50
                layers={}
                for seed in range(first,first+5):
                    if (n,m,seed) in done:
                        continue
                    ref=reference(n,m,seed)
                    for idx in range(len(methods)):
                        name=methods[(seed+idx)%len(methods)]
                        verify=name.startswith("verified")
                        exp=3 if verify else choice[n,m,name]
                        tol=10.**-exp
                        if name not in layers:
                            layers[name]=(VerifiedQP(tol,"G3" if name=="verified-local" else "G0")
                                        if verify else build(name,n,m,tol))
                            measure(name,layers[name],data(n,m,42),tol)
                        layer=layers[name]
                        qp=data(n,m,seed)
                        result=dict(split=split,n=n,m=m,seed=seed,method=name,exp=exp,order=idx,
                              passed=0,finite=0,forward="",backward="",total="",max_violation="",
                              warnings="",x_rel="",worst="",dp_rel="",dQ_rel="",stable="",ref_kkt="",
                              initial_steps="",retry_steps="",retried="",max_residual="",certified="")
                        start=time.perf_counter()
                        try:
                            stats,x,dp,dQ=measure(name,layer,qp,tol)
                            result.update(stats)
                            result.update(metrics(ref,x,dp,dQ))
                            result["passed"]=int(stats["finite"] and result["worst"]<=1e-5)
                        except UnstableFace as exc:
                            result["total"]=time.perf_counter()-start
                            result["warnings"]=str(exc)
                        if verify:
                            result.update(layer.stats)
                        rows.append(result)
                    save_rows(D/"tested.csv",rows)
                    print(n,m,seed,len(rows),flush=True)


if __name__=="__main__":
    run()
