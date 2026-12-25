"""A complete 2 x 2 test with identical threshold and dual treatment.

Four cyclic orderings per data batch. No fitting, no retuning on the test set.
"""

if __name__ == "__main__" and not __package__:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from exp2.common import ROOT, data, measure, save_rows, records, torch
from exp2.adaptive.solver import BatchQP
from exp2.gradient.reference import reference, metrics
import argparse

D = ROOT / "ablation"
METHODS = ["G0","G1","G2","G3"]


def designs(kind):
    if kind == "nominal":
        return [(n,n*k,e,e) for n in (25,50,100) for k in (1,2) for e in (3,5)]
    # Use both original calibration decisions, not only previously successful settings.
    rows = records(ROOT / "equal/new_selection.csv")
    select = {(int(r["n"]),int(r["m"]),int(r["target"]),r["solver"]):int(r["exp"]) for r in rows}
    return [(n,n*k,e,[select[n,n*k,e,s+"-t2-rescaled"] for s in ("G0","G3")])
            for n in (25,50,100) for k in (1,2) for e in (3,5)]


def run(kind):
    path = D / ("factor_"+kind+".csv")
    rows = records(path)
    done = {(int(r["n"]),int(r["m"]),int(r["target"]),int(r["seed"])) for r in rows}
    for n,m,target,choice in designs(kind):
        if all((n,m,target,s) in done for s in range(20,25)):
            continue
        exps = [choice]*4 if kind=="nominal" else [choice[0]]*2+[choice[1]]*2
        layers = [BatchQP(10.**-e,group=g,threshold=2.,rescale=True)
                  for g,e in zip(METHODS,exps)]
        for j in range(4):
            measure(METHODS[j], layers[j], data(n,m,42),10.**-exps[j])
        for seed in range(20,25):
            if (n,m,target,seed) in done:
                continue
            ref = reference(n,m,seed)
            for rep in range(4):
                outputs = {}
                for order in range(4):
                    j = (seed+target+m//n+rep+order)%4
                    g,layer = METHODS[j],layers[j]
                    info,*out = measure(g,layer,data(n,m,seed),10.**-exps[j])
                    outputs[g] = (layer.stats.copy(),out)
                    valid = metrics(ref,*out)
                    passed = int(info["finite"] and valid["worst"]<=10.**-target)
                    rows.append(dict(n=n,m=m,seed=seed,target=target,exp=exps[j],
                                     rep=rep,order=order,group=g,passed=passed,
                                     **info,**layer.stats,**valid))
                for a,b in (("G0","G1"),("G2","G3")):
                    assert outputs[a][0]["steps"]==outputs[b][0]["steps"]
                    for left,right in zip(outputs[a][1],outputs[b][1]):
                        torch.testing.assert_close(left,right,atol=1e-8,rtol=1e-7)
            save_rows(path,rows)
        print(kind,n,m,target,len(rows),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode",choices=["nominal","equal","both"],default="both")
    arg = p.parse_args()
    for run_type in ["nominal","equal"] if arg.mode=="both" else [arg.mode]:
        run(run_type)
