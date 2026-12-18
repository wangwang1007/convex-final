from bench import *
for n in (25,100,250):
    for mode in ('paper',):
        args=dataset(n,mode,37)
        for aa in (False,True):
            r=solve(args,1e-5,aa,True)
            print(n,aa,r[3]['iter']+1,r[3]['stats'],round(r[4],3))
            print([(i,round(a,2),round(b,2)) for i,a,b in r[3]['trace'][:14]])
