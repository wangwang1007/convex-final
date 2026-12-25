"""Reproducible falsification tests: a null direction and all five input VJPs."""

if __name__ == "__main__" and not __package__:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from exp2.common import ROOT, np, torch, data, model, save_rows
from exp2.adaptive.solver import BatchQP
from exp2.gradient.reference import oracle
from exp2.gradient.verified import VerifiedQP, UnstableFace

out = ROOT/"gradient"


def null_direction():
    """Check the unmodified upstream layer, including a full-row-rank example."""
    Q = torch.eye(2, dtype=torch.float64)[None]
    p = Q.new_tensor([[[-2.], [1.]]])
    A = Q.new_tensor([[[1., 0.], [1., 0.]]])
    lo = torch.full_like(p, -3.)
    hi = Q.new_tensor([[[.5], [2.]]])
    expected = Q.new_tensor([[[.5], [-1.]]])
    rows = []
    for m in (1, 2):
        # Row two, when present, is inactive. Both QPs have the same solution.
        layers = {
            "SCQPTH": model("SCQPTH", 2, m, 1e-10),
            "direct": BatchQP.local(1e-10, derivative="direct"),
            "compact": BatchQP.local(1e-10, derivative="compact"),
            "verified": VerifiedQP(),
        }
        for name, layer in layers.items():
            linear = p.clone().requires_grad_()
            x = layer(Q, linear, A[:, :m], lo[:, :m], hi[:, :m])
            torch.testing.assert_close(x, expected, atol=1e-7, rtol=0)
            x[0, 1, 0].backward()
            dp2 = linear.grad[0, 1, 0].item()
            # The first assertion reproduces the upstream failure at this revision.
            target = 0. if name == "SCQPTH" else -1.
            assert abs(dp2 - target) < 1e-10, (m, name, dp2)
            rows.append(dict(m=m, n=2, rank=1, method=name, x2=x[0, 1, 0].item(),
                             dp2=dp2, truth=-1, error=abs(dp2+1)))
    save_rows(out / "null_direction.csv", rows)


def counterexample():
    rows=[]
    for delta in [0.,1e-8,1e-6,1e-5,1e-4,1e-3,1e-2,1e-1,1.]:
        Q = torch.eye(2,dtype=torch.float64)[None]
        p = torch.tensor([[[-2.],[1.]]],dtype=Q.dtype)
        A = torch.tensor([[[1.,0.],[1.,delta]]],dtype=Q.dtype)
        lo = torch.full_like(p,-3.)
        hi = torch.tensor([[[.5],[2.]]],dtype=Q.dtype)
        # x=(.5,-1), y=(1.5,0) for every delta. The same active row is independent.
        g = torch.tensor([[[0.],[1.]]],dtype=Q.dtype)
        for mode in ("original","direct","compact","vendor_kkt"):
            inputs=[v.clone().requires_grad_() for v in [Q,p,A,lo,hi]]
            layer=BatchQP.local(1e-10,derivative=mode)
            x=layer(*inputs)
            x.backward(g)
            v=inputs[1].grad[0,1,0].item()
            assert abs(x[0,1,0].item()+1)<1e-7
            if mode in ("compact","direct"):
                assert abs(v+1)<1e-10
            if delta==0 and mode=="original":
                assert abs(v)<1e-12
            rows.append(dict(delta=delta,method=mode,rank=1+int(delta>0),
                             x2=x[0,1,0].item(),dp2=v,truth=-1,error=abs(v+1)))
    save_rows(out/"counterexample.csv",rows)


def checks():
    rng=np.random.default_rng(650)
    rows=[]
    for n,m in ((25,15),(25,25),(25,50)):
        for idx,example in enumerate(zip(*data(n,m,40,requires_grad=False)[:5])):
            if idx==8:
                break
            args=[v.numpy() for v in example]
            x,y,_=oracle(*args)
            g=rng.standard_normal((n,1))
            # Use a fresh PyTorch graph for each mode, no oracle in the layer.
            estimates={}
            for mode in ("original","compact","direct","verified"):
                layer=VerifiedQP() if mode=="verified" else BatchQP.local(1e-10,derivative=mode)
                batch=[v[None].clone().requires_grad_() for v in example]
                obj=layer(*batch)
                obj.backward(torch.from_numpy(g[None]))
                estimates[mode]=[v.grad[0].numpy() for v in batch]
            for j,variable in enumerate(("Q","p","A","lower","upper")):
                direction=rng.standard_normal(args[j].shape)
                if j==0:
                    direction=(direction+direction.T)/2
                direction/=np.linalg.norm(direction)
                outputs=[]
                stable=True
                h=1e-5
                for sign in (-1.,1.):
                    copy=args.copy()
                    copy[j]=copy[j]+sign*h*direction
                    xx,yy,_=oracle(*copy)
                    stable &= np.array_equal(np.sign(yy)*(np.abs(yy)>1e-6),np.sign(y)*(np.abs(y)>1e-6))
                    outputs.append((g*xx).sum())
                fd=(outputs[1]-outputs[0])/(2*h)
                row=dict(n=n,m=m,seed=40,index=idx,variable=variable,stable=int(stable),fd=fd)
                for method,grads in estimates.items():
                    pred=(grads[j]*direction).sum()
                    row[method]=pred
                    row[method+"_error"]=abs(pred-fd)
                rows.append(row)
    save_rows(out/"vjp_fd.csv",rows)
    stable=[r for r in rows if r["stable"]]
    print("FD",len(rows),"stable",len(stable),"max",max(r["compact_error"] for r in stable))
    assert len(stable)>=110
    for mode in ("compact","direct","verified"):
        assert max(r[mode+"_error"] for r in stable)<1e-5


def invalid():
    one = torch.ones((1, 1, 1), dtype=torch.float64)
    layer = VerifiedQP()
    for upper in (1., 1.+1e-12, .5, float("inf"), float("nan")):
        try:
            layer(one, -2*one, one, one, upper*one)
        except UnstableFace as err:
            assert "Bounds" in str(err)
        else:
            raise AssertionError("Expected rejection of invalid or inseparable bounds")
    # Neither a weak active bound nor duplicated active rows admits the general guarantee.
    from exp2.gradient.derivative import adjoint
    Q=torch.eye(2,dtype=torch.float64)[None]
    A=torch.tensor([[[1.,0.],[1.,0.]]],dtype=Q.dtype)
    hi=torch.ones((1,2,1),dtype=Q.dtype)
    for y in (hi,hi*0):
        try:
            adjoint(hi,hi,hi,y,Q,A,-hi,hi)
        except RuntimeError as e:
            if "Weak" not in str(e) and "LICQ" not in str(e):
                raise
        else:
            raise AssertionError("Expected rejection on a degenerate active set")
    for p1 in (-1.,-2.):
        p=torch.tensor([[[p1],[0.]]],dtype=Q.dtype)
        try:
            VerifiedQP()(Q,p,A,-hi,hi)
        except UnstableFace:
            pass
        else:
            raise AssertionError("Expected refusal to certify duplicate active constraints")


if __name__=="__main__":
    null_direction()
    counterexample()
    checks()
    invalid()
    print("Analytic example, directional differences and degeneracy guards passed.")
