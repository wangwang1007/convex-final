"""Check the distributed data and implementation without overwriting measurements."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
STUDIES = ("adaptive", "ablation", "cross", "equal", "gradient", "results")
TASKS = (
    "quickstart.py", "verify.py", "gradient/reference.py", "gradient/check_vjp.py",
    "summarize.py", "audit.py", "validation.py", "figures.py", "validation_figures.py",
)


def regenerated(path):
    return (path.stem.endswith(("_summary", "_overall", "_cells", "_pairs")) or
            path.stem in {"summary", "coverage", "effects", "paired", "new_paired",
                          "backward_sum", "null_direction", "finite_difference",
                          "counterexample", "vjp_fd"})


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so numerical assertions are enabled.")
    with TemporaryDirectory(prefix="scqpth-b-") as tmp:
        base = Path(tmp)
        dest = base / "exp2"
        for package in ("scqpth", "scqpth_bench"):
            vendor = Path("exp1") / "vendor" / package
            shutil.copytree(ROOT.parent / vendor, base / vendor,
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        # No local environments, figures, cached reference solves or other experiments.
        for folder in ("", *STUDIES):
            (dest / folder).mkdir(exist_ok=True)
            for ext in ("*.py", "*.csv"):
                for src in (ROOT / folder).glob(ext):
                    if src.suffix == ".csv" and regenerated(src):
                        continue
                    shutil.copyfile(src, dest / folder / src.name)
        env = {**os.environ, "PYTHONUTF8": "1", "MPLCONFIGDIR": str(base / "mpl")}
        env.pop("PYTHONPATH", None)
        for entry in TASKS:
            print(f"\nRunning {entry}", flush=True)
            subprocess.run([sys.executable, "-B", entry], cwd=dest, env=env, check=True)
        for expected in (p for name in STUDIES for p in (ROOT / name).glob("*.png")):
            assert (dest / expected.relative_to(ROOT)).is_file(), expected
        for i in range(3, 7):
            assert (dest / "results" / "figures" / f"figure{i}.png").is_file()
        # Check that published tables match their raw records even if the bundled
        # summaries were edited separately. Floating point reductions can vary.
        import pandas as pd
        for path in sorted(p for name in STUDIES for p in (ROOT / name).glob("*.csv")):
            if not regenerated(path):
                continue
            rebuilt = dest / path.relative_to(ROOT)
            # Finite differences involve cancellation. Validate those numerically
            # in the tests above instead of matching machine-specific roundoff.
            if path.stem in {"finite_difference", "vjp_fd", "counterexample"}:
                assert len(pd.read_csv(rebuilt)) == len(pd.read_csv(path))
                continue
            pd.testing.assert_frame_equal(pd.read_csv(path), pd.read_csv(rebuilt),
                                          check_dtype=False, rtol=1e-7, atol=1e-12,
                                          obj=str(path.relative_to(ROOT)))
    print("Experiment 2 checks passed. No benchmark timings were replaced.")


if __name__ == "__main__":
    main()
