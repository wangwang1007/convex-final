"""Rebuild coverage, timing, mechanism and accuracy tables from per-batch CSVs."""

if __name__ == "__main__" and not __package__:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from exp2 import common as c
import pandas as pd
from math import sqrt
from itertools import product

D = c.ROOT / "results"


def table(name):
    """Tables live alongside their experiments, including derived summaries."""
    stem = name.split("_")[0]
    if stem in {"raw", "summary", "coverage"}:
        return D / (name + ".csv")
    if stem in {"peers", "profile", "checks", "batch", "crossover", "lu", "intervention", "scaling"}:
        section = "adaptive"
    elif stem in {"rank", "counterexample", "finite", "vjp", "backward"}:
        section = "gradient"
    elif stem in {"ablation", "active", "effects", "factor", "holdout", "larger", "mechanism", "switch"}:
        section = "ablation"
    elif stem in {"cross", "confirmation"}:
        section = "cross"
    elif stem in {"new", "equal", "selection", "calibration", "paired", "tested"}:
        section = "equal"
    else:
        raise ValueError("Unknown experiment table: " + name)
    return c.ROOT / section / (name + ".csv")


def load(name):
    return pd.read_csv(table(name))


def write(name, df):
    df.to_csv(table(name), index=False, float_format="%.12g")


def main_grid():
    raw = load("raw")
    key = ["n", "m", "exp", "seed", "solver"]
    assert not raw.duplicated(key).any()
    grid = []
    for n, k, exp, seed, solver in product(c.SIZES, (1, 2), (3, 5), range(10), c.SOLVERS):
        if solver == "CVXPYLayers" and n > 500:
            continue
        m = n*k
        skip = (solver == "QPTH" and m > 1000 or solver == "CVXPYLayers" and n > 250
                or solver == "SCQPTH" and m > 1500)
        grid.append([n, m, exp, seed, solver, "memory_guard" if skip else "not_run"])
    coverage = pd.DataFrame(grid, columns=key+["status"]).merge(raw, how="left", on=key)
    assert len(coverage) == 880
    coverage.loc[coverage.finite == 1, "status"] = "ok"
    coverage.loc[coverage.finite == 0, "status"] = "failed"
    write("coverage", coverage[key+["status", "warnings"]])
    print("Paper grid", coverage.status.value_counts().to_dict())
    out = []
    for (n, m, exp, solver), block in coverage.groupby(["n", "m", "exp", "solver"]):
        ok = block[block.status == "ok"]
        row = dict(n=n, m=m, exp=exp, solver=solver, batches=len(ok),
                   complete=int(len(ok)==10), violation=ok.max_violation.max())
        for col in ("forward", "backward", "total"):
            row[col] = ok[col].median()
            row[col+"_err"] = 1.96*ok[col].std()/sqrt(len(ok)) if len(ok)>1 else None
        out.append(row)
    df = pd.DataFrame(out)
    write("summary", df)
    return df


def studies():
    for name in ("ablation", "cross", "mechanism", "active", "scaling", "equal", "switch",
                 "holdout", "new_equal", "larger"):
        if not table(name).exists():
            continue
        raw = load(name)
        setting = dict(scaling="spread", equal="target", new_equal="target").get(name, "exp")
        keys = ["n", "m", setting, "solver"]
        assert not raw.duplicated(keys+["seed"]).any()
        assert ((raw.total-raw.forward-raw.backward).abs() < 1e-9).all()
        out = []
        for uid, group in raw.groupby(keys):
            row = dict(zip(keys, uid))
            row.update(batches=len(group), finite=group.finite.sum(),
                       steps_sum=group.steps.sum(min_count=1), refactors_sum=group.refactors.sum(min_count=1),
                       total_sum=group.total.sum(), worst_max=group.worst.max(),
                       stable=group.stable.sum(), ref_kkt_max=group.ref_kkt.max())
            for k in ["forward", "backward", "total", "x_rel", "dp_rel", "dQ_rel", "max_violation"]:
                row[k] = group[k].median()
            if name.endswith("equal"):
                row["exp"] = group.exp.iloc[0]
                row["passed"] = group.passed.sum()
                if row["passed"] == 5 and len(group) == 5:
                    row["qualified_median"] = row["total"]
                else:
                    row["qualified_median"] = None
            if name == "scaling":
                row["original_violation"] = group.original_violation.median()
                row["converged"] = group.converged.sum()
            out.append(row)
        write(name+"_summary", pd.DataFrame(out))
        if name in ("ablation", "mechanism", "active", "cross", "holdout", "larger"):
            overall = raw.groupby(["exp", "solver"]).agg(
                batches=("total","size"), steps=("steps",lambda s:s.sum(min_count=1)),
                refactors=("refactors",lambda s:s.sum(min_count=1)), forward=("forward","sum"),
                backward=("backward","sum"), total=("total","sum"), x_rel=("x_rel","median"),
                dp_rel=("dp_rel","median"), dQ_rel=("dQ_rel","median")).reset_index()
            write(name+"_overall", overall)
        print(name, len(raw), "nonfinite", (raw.finite != 1).sum(), "max ref KKT", raw.ref_kkt.max())


def mechanism():
    checks = load("checks")
    g = checks[(checks.group=="G0") & (checks.trigger==1)]
    print("G0 triggers", len(g), "solely stopped", (g.crossed==g.stop_trigger).sum())
    combined = load("profile").groupby("group")[["refactors","changed","initial_s","refactor_s",
                                                 "total","calls","checks"]].sum().reset_index()
    combined["share"] = combined.refactor_s/combined.total
    write("profile_summary", combined)
    compare("equal", "paired")
    if table("new_equal").exists():
        compare("new_equal", "new_paired")


def compare(source, output):
    equal = load(source)
    base = equal[equal.solver=="SCQPTH"]
    keys = ["n", "m", "seed", "target"]
    pairs = []
    for alt in sorted(set(equal.solver) - {"SCQPTH"}):
        df = base.merge(equal[equal.solver == alt], on=keys, suffixes=("_base", "_alt"))
        for key, chunk in df.groupby(["n", "m", "target"]):
            matched = chunk[(chunk.passed_base==1)&(chunk.passed_alt==1)]
            ratio = matched.total_base.median()/matched.total_alt.median() if len(matched) else None
            pairs.append(dict(n=key[0], m=key[1], target=key[2], solver=alt, paired=len(matched),
                              speedup_if_all=ratio if len(matched)==5 else None,
                              matched_speedup=ratio, passed_base=chunk.passed_base.sum(),
                              passed_alt=chunk.passed_alt.sum()))
    write(output, pd.DataFrame(pairs))


if __name__ == "__main__":
    main_grid()
    studies()
    mechanism()
