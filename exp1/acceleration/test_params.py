from solver import *
from time import perf_counter
for n in (10,100,500):
 for mode in ("script","paper"):
    args=data(n,mode,20)
    for a,r in ((1.4,1.),(1.6,1.),(1.7,1.),(1.5,0.7),(1.5,1.3),(1.4,0.8)):
        t0=perf_counter()
        x,z,y,it=box(*args,1e-5,alpha=a,factor=r,interval=5)
        print(n,mode,a,r,it,round(perf_counter()-t0,4))
