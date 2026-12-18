"""Create a local instrumented copy. Upstream sources remain untouched."""
from pathlib import Path
base=Path(__file__).resolve().parent
src=(base.parent/'vendor/scqpth/scqpth/scqpth.py').read_text()
def insert(key,code):
    global src
    assert src.count(key)==1,key
    src=src.replace(key,code+'\n'+key)
insert('import torch\n','# Experiment 1 adaptation of ipo-lab/scqpth (see vendor/scqpth/LICENSE).\nfrom mixing import Anderson')
insert('        x = sol.get(\'x\')\n        z = sol.get', '''        control["info"] = {k:sol[k] for k in ("z","y","iter","is_optimal","is_infeas","trace","stats")}''')
insert('    # --- main loop', '''    trace = []
    aa = Anderson(lb,ub) if control.get("aa",False) else None
    refactors = 0''')
insert('                rho_new = rho * ratio','''                refactors += 1
                if aa:
                    aa.clear()''')
insert('        # --- projection to sub-space:', '''        if aa:
            if i == alpha_iter+1:
                aa.clear()
            z_before = z''')
insert('            # --- check for optimality', '''            if control.get("trace"):
                trace.append((i+1,(primal_error/tol_primal).max().item(),(dual_error/tol_dual).max().item()))''')
insert('    # --- reverse the scaling:', '''        if aa and i==0:
            # Wait for the first penalty update when most samples start inside the box.
            wait = 175 if (u.abs().amax(dim=1)==0).float().mean().item() > .5 else 0
        if aa and wait <= i < max_iters-2:
            if i%check_solved==0:
                ratio_now = torch.maximum(primal_error/tol_primal,dual_error/tol_dual)
                aa.mask = (ratio_now >= 1) & (rho > 1e-4)
            x,z,u = aa.advance(i,x_prev,z_before,u_prev,x,z,u,check_solved,alpha_iter+1)
''')
insert('        sol = {"x": x, "z": z, "y": y, "y_pos": y_pos, "y_neg": y_neg,','''        stats=(refactors,int(aa.attempts) if aa else 0,int(aa.rejected) if aa else 0)''')
src=src.replace('sol = {"x": x, "z": z, "y": y, "y_pos":','sol = {"trace":trace,"stats":stats,"x": x, "z": z, "y": y, "y_pos":')
(base/'paired_solver.py').write_text(src)
