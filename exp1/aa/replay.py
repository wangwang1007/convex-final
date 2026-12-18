"""Untimed validation on regenerated seed 0 and convergence curves."""
from bench import *
import numpy as np

def replay():
    with (here/'paired.csv').open() as f:
        db={(r["mode"],int(r["exp"]),int(r["n"])):r for r in csv.DictReader(f) if r['seed']=='0'}
    with (here/'trace.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['mode','n','exp','seed','model','iteration','max_primal_ratio','max_dual_ratio'])
        for mode in ('script','paper'):
            for n in [100,250]:
                for exp in [3,5]:
                    data=dataset(n,mode,0)
                    eps=10.**-exp
                    original=solve(data,eps,False,original=True)
                    for aa in (False,True):
                        result=solve(data,eps,aa,True)
                        key='aa' if aa else 'base'
                        if not aa:
                            for a,b in zip(original[:3],result[:3]):
                                assert torch.equal(a,b)
                        info=result[3]
                        assert info['iter']+1==int(db[mode,exp,n][key+'_iterations'])
                        for row in info['trace']:
                            writer.writerow([mode,n,exp,0,key,*row])
                    print('PASS exact original x,dQ,dp and replay iteration counts',mode,n,exp)

if __name__=='__main__':
    replay()
