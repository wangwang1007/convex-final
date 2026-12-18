from solver import *
from time import perf_counter
for n in (50,100,250):
 for mode in ("script","paper"):
    args=data(n,mode,19)
    for f,kw in [(baseline,{})]+[(box,dict(power=t)) for t in (.5,.65,.75,.9,1)]:
        t0=perf_counter()
        x,z,y,it=f(*args,1e-5,**kw)
        print(n,mode,kw,it,round(perf_counter()-t0,4),round(check(x,z,y,args[0]@x,args[1]).max().item(),8))
