"""Compare normal batch stopping times at fixed target index 12."""

if __name__ == "__main__" and not __package__:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from exp2.common import ROOT, data, save_rows
from exp2.adaptive.solver import solve


def main():
    rows=[]
    for seed in (0,1,2):
        args=data(25,50,seed,requires_grad=False)[:5]
        for size in (1,4,8,16,32):
            peers=[12]+[j for j in range(32) if j!=12][:size-1]
            for label,idx in (("copies",[12]*size),("mixed",peers)):
                for name,options in (("G0",{}),("G3",dict(group="G3")),
                                     ("local",dict(group="G3",threshold=2.,rescale=True))):
                    x,z,y,stats=solve(*(v[idx] for v in args),tol=1e-5,**options)
                    assert stats["converged"]==size
                    rows.append(dict(seed=seed,target=12,batch=size,composition=label,
                                     solver=name,**stats))
    save_rows(ROOT/"adaptive/batch_size.csv",rows)
    print("All",len(rows),"batches converged")


if __name__=="__main__":
    main()
