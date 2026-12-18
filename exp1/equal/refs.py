"""Fresh, held-out OSQP reference batches."""
from pathlib import Path
import sys,time
here=Path(__file__).resolve().parent
root=here.parent
sys.path.insert(0,str(root/'kkt'))
from reference import data,get_ref,np
sizes=[100,250,500]
modes=['script','paper']
test=list(range(10,15))
folder=here/'reference'
def generate():
    folder.mkdir(exist_ok=True)
    for n in sizes:
        for mode in modes:
            for seed in test:
                dest=folder/f'{n}-{mode}-{seed}.npz'
                if dest.exists():continue
                x,y,dp,stats=get_ref(data(n,mode,seed))
                assert stats[:,4].max()<1e-8
                tmp=dest.with_suffix('.tmp.npz')
                np.savez_compressed(tmp,x=x,y=y,dp=dp,stats=stats)
                tmp.replace(dest)
                print(time.strftime('%H:%M:%S'),n,mode,seed,stats[:,4].max(),flush=True)
if __name__=='__main__':
    generate()
    print('DONE')
