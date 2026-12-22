"""Parse Kenneth French 49 Industry Portfolios + FF5 + Momentum daily CSVs
and build a clean, self-contained weekly dataset for reproducible experiments.

Data source (public academic standard, CRSP-based):
  https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data"
RAW_DIR = DATA_DIR / "raw"

# 8 macro-sector grouping covering all 49 Kenneth French industries (1-to-1)
SECTOR_MAP = {
    "Consumer_Staples": ["Agric", "Food", "Soda", "Beer", "Smoke", "Hshld"],
    "Consumer_Discretionary": ["Toys", "Fun", "Books", "Clths", "Rtail", "Meals", "PerSv"],
    "Healthcare": ["Hlth", "MedEq", "Drugs"],
    "Materials_Energy": ["Chems", "Rubbr", "Txtls", "BldMt", "Steel", "Gold", "Mines", "Coal", "Oil", "Paper", "Boxes"],
    "Industrials": ["Cnstr", "FabPr", "Mach", "ElcEq", "Autos", "Aero", "Ships", "Guns", "Trans", "Whlsl"],
    "Tech_Comms": ["Hardw", "Softw", "Chips", "LabEq", "BusSv", "Telcm"],
    "Utilities": ["Util"],
    "Financials_Other": ["Banks", "Insur", "RlEst", "Fin", "Other"],
}


def parse_kf_daily_table(csv_path: Path) -> pd.DataFrame:
    """Parse the first daily table (Value-Weighted for Ind49, or factor table)."""
    lines = csv_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    header_idx = None
    for idx, line in enumerate(lines):
        # First data line starts with an 8-digit YYYYMMDD date
        if re.match(r"^\s*\d{8}\s*,", line):
            header_idx = idx - 1
            break
    if header_idx is None:
        raise ValueError(f"Could not find daily table header in {csv_path}")

    cols = [c.strip() for c in lines[header_idx].split(",")]
    cols[0] = "Date"
    rows = []
    for line in lines[header_idx + 1 :]:
        if not re.match(r"^\s*\d{8}\s*,", line):
            break
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == len(cols):
            rows.append(parts)

    df = pd.DataFrame(rows, columns=cols)
    df["Date"] = pd.to_datetime(df["Date"], format="%Y%m%d")
    df = df.set_index("Date").sort_index()
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    # Kenneth French encodes missing observations as -99.99 or -999
    df = df.where(df > -90.0, np.nan)
    # Convert percentage returns to decimal returns
    return df / 100.0


def build_weekly_dataset(start_date: str = "2008-01-01", end_date: str = "2026-10-31") -> pd.DataFrame:
    ind49 = parse_kf_daily_table(RAW_DIR / "49_Industry_Portfolios_Daily.csv")
    ff5 = parse_kf_daily_table(RAW_DIR / "F-F_Research_Data_5_Factors_2x3_daily.csv")
    mom = parse_kf_daily_table(RAW_DIR / "F-F_Momentum_Factor_daily.csv")

    # Verify sector map matches all 49 columns exactly
    mapped = [col for cols in SECTOR_MAP.values() for col in cols]
    assert set(mapped) == set(ind49.columns) and len(mapped) == 49, (
        f"Sector map mismatch: missing={set(ind49.columns)-set(mapped)}, extra={set(mapped)-set(ind49.columns)}"
    )

    daily = ind49.join(ff5, how="inner").join(mom, how="inner")
    daily = daily.loc[start_date:end_date].dropna()

    # Compound daily returns to Friday-anchored weekly returns: prod(1 + r) - 1
    weekly = (1.0 + daily).resample("W-FRI").prod() - 1.0
    # Drop partial weeks with fewer than 3 trading days
    counts = daily.iloc[:, 0].resample("W-FRI").count()
    weekly = weekly.loc[counts >= 3].dropna()

    # Save both daily returns (compact float) for rolling covariance estimation and weekly returns
    out_daily = DATA_DIR / "ff49_daily_2008_2026.csv.gz"
    out_weekly = DATA_DIR / "ff49_weekly_2008_2026.csv"
    daily.round(6).to_csv(out_daily, compression="gzip")
    weekly.round(6).to_csv(out_weekly)

    print(f"Daily rows:  {len(daily)} ({daily.index.min().date()} to {daily.index.max().date()})")
    print(f"Weekly rows: {len(weekly)} ({weekly.index.min().date()} to {weekly.index.max().date()})")
    print(f"Columns:     {len(ind49.columns)} industries + {len(ff5.columns) + len(mom.columns)} factors")
    print(f"Saved: {out_weekly} ({out_weekly.stat().st_size / 1024:.1f} KB)")
    print(f"Saved: {out_daily} ({out_daily.stat().st_size / 1024:.1f} KB)")
    return weekly


if __name__ == "__main__":
    build_weekly_dataset()
