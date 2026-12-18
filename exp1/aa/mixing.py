"""Regularized Anderson mixing, one small independent least-squares fit per QP."""
import torch

class Anderson:
    def __init__(self, lo, hi, depth=5, stride=3):
        self.lo, self.hi = lo, hi
        self.depth, self.stride = depth, stride
        self.attempts = 0
        self.rejected = 0
        self.clear()

    def clear(self):
        self.history = []
        self.pending = None

    def advance(self, i, x0, z0, u0, x, z, u, check, switch):
        # SCQPTH's relaxation uses the previous x. Keep x as well as v=z+u.
        # The projection determines z and u uniquely from v.
        if self.pending is not None:
            prev_norm, old = self.pending
            self.pending = None
            d = torch.cat((x-x0, (z+u)-(z0+u0)),dim=1)
            good = d.norm(dim=1,keepdim=True) <= prev_norm
            self.rejected = self.rejected + ((~good)&self.mask).sum()
            # If the candidate failed, retain the last ordinary output for that QP.
            return tuple(torch.where(good|(~self.mask),t,s) for t,s in zip((x,z,u),old))
        # Never extrapolate on or immediately before a stopping or parameter check.
        if i%self.stride or i%check in (0,check-1) or i==switch-1:
            return x,z,u
        f = torch.cat((x,z+u),dim=1)
        g = f - torch.cat((x0,z0+u0),dim=1)
        self.history.append((f,g))
        if len(self.history)>self.depth+1:
            self.history.pop(0)
        if len(self.history)<3:
            return x,z,u
        # Solve min ||g-Dg*c||^2 + lambda ||c||^2. Differences are to the newest pair.
        fs,gs = zip(*self.history[:-1])
        dg = g-torch.cat(gs,dim=2)
        gram = dg.mT @ dg
        diag = gram.diagonal(dim1=1,dim2=2)
        diag.add_(1e-8 * diag.mean(1,keepdim=True) + 1e-28)
        coef = torch.linalg.solve(gram,dg.mT @ g)
        candidate = f - (f-torch.cat(fs,dim=2)) @ coef
        xx,v = candidate.split((x.shape[1],z.shape[1]),dim=1)
        zz = torch.clamp(v,min=self.lo,max=self.hi)
        self.pending = (g.norm(dim=1,keepdim=True),(x,z,u))
        self.attempts = self.attempts + self.mask.sum()
        return tuple(torch.where(self.mask,t,s) for t,s in zip((xx,zz,v-zz),(x,z,u)))
