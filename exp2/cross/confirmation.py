"""End-to-end comparisons including independent solvers and upstream KKT."""

if __name__ == "__main__" and not __package__:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from exp2.common import ROOT, model, measure, data, records, save_rows, SOLVERS, torch
from exp2.adaptive.solver import BatchQP
from exp2.gradient.reference import metrics,reference
import argparse

CORE=("SCQPTH","local-original","batch-compact","local-compact","local-direct")


def build(method,n,m,tol):
    if method in SOLVERS:
        return model(method,n,m,tol)
    if method=="batch-compact":
        return BatchQP(tol,group="G0",threshold=2.,rescale=True,derivative="compact")
    return BatchQP.local(tol,derivative=method.split("-")[1])


def run(large):
    path=ROOT/"cross/confirmation.csv"
    rows=records(path)
    done={(int(r["n"]),int(r["m"]),int(r["exp"]),int(r["seed"])) for r in rows}
    for n in ((250,) if large else (25,50,100)):
        names=CORE if large else CORE+("local-vendor_kkt","QPTH","CVXPYLayers")
        for m in (n,2*n):
            for exp in ((5,) if large else (3,5)):
                tol=10.**-exp
                layers={}
                for seed in range(30,33 if large else 35):
                    if (n,m,exp,seed) in done:
                        continue
                    ref=reference(n,m,seed)
                    if not layers:
                        for name in names:
                            layers[name]=build(name,n,m,tol)
                            measure(name,layers[name],data(n,m,42),tol)
                    offset=(n+seed+m//n+exp)%len(names)
                    xs=[]
                    for pos,method in enumerate(names[offset:]+names[:offset]):
                        layer=layers[method]
                        info,x,dp,dQ=measure(method,layer,data(n,m,seed),tol)
                        assert info["finite"]
                        if method.startswith("local-"):
                            xs.append(x)
                        stats=getattr(layer,"stats",{})
                        rows.append(dict(n=n,m=m,seed=seed,exp=exp,method=method,order=pos,
                            steps=stats.get("steps",""),converged=stats.get("converged",""),
                            **info,**metrics(ref,x,dp,dQ)))
                    for v in xs[1:]:
                        torch.testing.assert_close(v,xs[0],atol=1e-12,rtol=1e-11)
                    save_rows(path,rows)
                    print(n,m,exp,seed,len(rows),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--large",action="store_true")
    run(False)
    if parser.parse_args().large:
        run(True)
