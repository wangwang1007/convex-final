"""Numerical parity checks for the general constraints and the four ablations."""

if __name__ == "__main__" and not __package__:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from exp2 import common as c
from exp2.adaptive.solver import solve, BatchQP
from scqpth.scqpth import scqpth_solve
from scqpth.control import scqpth_control


def main():
    for n in (3, 10, 25, 50):
        for m in (n, 2*n):
            original = c.cvx_model(n, m, sparse=False)
            custom = c.cvx_model(n, m, sparse=True)
            for key in ("c", "A"):
                a, b = (getattr(item.compiler, key) for item in (original, custom))
                assert a.shape == b.shape and (a-b).nnz == 0
            assert original.cone_dims == custom.cone_dims
            print("DPP matrices verified", n, m)
    for n in (10, 50, 100):
        for m in (n, 2*n):
            for tol in (.001, .00001):
                inputs = c.data(n, m, 0, requires_grad=False)[:5]
                original = scqpth_solve(*inputs, scqpth_control(eps_abs=tol, eps_rel=tol))
                x, z, y, info = solve(*inputs, tol)
                assert info["steps"] == original["iter"] + 1
                for key, actual in zip(("x", "z", "y"), (x, z, y)):
                    c.torch.testing.assert_close(actual, original[key], atol=1e-11, rtol=1e-10)
                for a, b in (("G0", "G1"), ("G2", "G3")):
                    tests = []
                    for group in (a, b):
                        trace = []
                        layer = BatchQP(tol, group=group, trace=trace)
                        stats, *out = c.measure(group, layer, c.data(n, m, 0), tol)
                        assert stats["finite"] == 1
                        tests.append((layer.stats, trace, out))
                    left, right = tests
                    assert left[0]["steps"] == right[0]["steps"]
                    assert left[0]["converged"] == right[0]["converged"]
                    assert [t["mask"] for t in left[1]] == [t["mask"] for t in right[1]]
                    for t, u in zip(left[1], right[1]):
                        c.np.testing.assert_allclose(c.np.fromstring(t["rhos"], sep=" "),
                                                     c.np.fromstring(u["rhos"], sep=" "),
                                                     atol=1e-9, rtol=1e-8)
                    for u, v in zip(left[2], right[2]):
                        c.torch.testing.assert_close(u, v, atol=1e-8, rtol=1e-7)
                print("SCQPTH / G0 and cache checks passed", n, m, tol, info["steps"])
    # Include actual local rho changes: the default threshold often makes G3
    # behave exactly like fixed rho on these particular QPs.
    for n in (25, 50, 100):
        for m in (n, 2*n):
            baseline = None
            for group in ("G2", "G3", "switch"):
                trace = []
                layer = BatchQP(1e-5, group=group, threshold=2., rescale=True,
                                switch=.5, trace=trace)
                stats, *out = c.measure(group, layer, c.data(n, m, 20), 1e-5)
                assert stats["finite"] and layer.stats["converged"] == 32
                assert layer.stats["refactors"] > 0
                if baseline is None:
                    baseline = (out, trace, layer.stats["steps"])
                else:
                    previous, saved, steps = baseline
                    assert steps == layer.stats["steps"]
                    assert [t["mask"] for t in trace] == [t["mask"] for t in saved]
                    for a, b in zip(out, previous):
                        c.torch.testing.assert_close(a, b, atol=1e-8, rtol=1e-7)
            print("Active subset / full / switch parity", n, m)
    # Positive row units should cancel in the optional canonical wrapper.
    from exp2.adaptive.scaling import inputs
    for m in (25, 50):
        tests = []
        for spread in (0, 3):
            layer = BatchQP(1e-5, group="G3", normalize_rows=True)
            result = c.measure("G3", layer, inputs(25, m, 10, spread)[0], 1e-5)
            tests.append(result[1:])
        for a, b in zip(*tests):
            c.torch.testing.assert_close(a, b, atol=1e-7, rtol=1e-6)
        print("Row normalization parity", m)


if __name__ == "__main__":
    main()
