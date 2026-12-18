from bench import *
for n,m,s in [(10,"script",5),(25,"script",1),(50,"paper",5),(250,"script",1),(100,"paper",1)]:
    results=run(n,m,s)
    for e in (3,5):
        group=[r for r in results if r['exp']==e]
        print(n,m,e,[(k,np.nanmedian([r[k] for r in group]),np.nanmax([r[k] for r in group])) for k in ['base_x_rel','kkt_x_rel','base_dp_rel','kkt_dp_rel','kkt_pg']])
