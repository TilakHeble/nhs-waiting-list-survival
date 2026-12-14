"""Collect NHS England RTT waiting-times extracts and build the monthly panel.

    python scripts/collect.py                # April 2022 to the latest published month
    python scripts/collect.py --first-fy 2023

Resumable: downloaded zips and parsed months are kept and skipped on a rerun.
Output: data/processed/rtt_panel.parquet
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rttsurv.collect import download, list_months  # noqa: E402
from rttsurv.parse import KEYS, band_cols, fix_totals, harmonise_top_band, parse_zip  # noqa: E402

ZIPS = ROOT / "data" / "raw" / "zips"
INTERIM = ROOT / "data" / "interim"
OUT = ROOT / "data" / "processed" / "rtt_panel.parquet"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--first-fy", type=int, default=2022, help="first financial year (2022 = Apr 2022-Mar 2023)")
    ap.add_argument("--last-fy", type=int, default=2026)
    args = ap.parse_args()
    for d in (ZIPS, INTERIM, OUT.parent):
        d.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    s = requests.Session()
    print("Finding monthly files on NHS England...")
    months = list_months(args.first_fy, args.last_fy, s)
    if not months:
        sys.exit("No files found. Check your internet connection, or tell Claude the page layout may have changed.")
    print(f"{len(months)} months: {min(months)} to {max(months)}\n")

    for i, (month, url) in enumerate(months.items(), 1):
        part = INTERIM / f"{month}.parquet"
        if part.exists():
            continue
        z = download(url, ZIPS / f"{month}.zip", s)
        df = parse_zip(z, month)
        df.to_parquet(part, index=False)
        print(f"[{i}/{len(months)}] {month}: {len(df):,} rows  ({time.time() - t0:,.0f}s)")

    print("\nCombining months...")
    panel = pd.concat([pd.read_parquet(p) for p in sorted(INTERIM.glob("*.parquet"))], ignore_index=True)
    panel = harmonise_top_band(panel)
    bands = band_cols(panel.columns)
    panel[bands] = panel[bands].fillna(0).astype("int64")
    panel = fix_totals(panel)
    panel = panel[["month"] + KEYS + [c for c in panel.columns if c not in ["month"] + KEYS + bands] + bands]
    panel.to_parquet(OUT, index=False)

    nat = panel[panel.tf_code.str.upper().eq("C_999")].groupby(["month", "part"])["total_all"].sum().unstack()
    print(f"\nSaved {OUT.relative_to(ROOT)}: {len(panel):,} rows, {panel.provider_code.nunique()} providers, "
          f"{panel.tf_code.nunique()} treatment functions, {len(bands)} week bands")
    print("\nEngland totals (all specialties), last 3 months:")
    print(nat.tail(3).to_string())
    print(f"\nDone in {(time.time() - t0) / 60:.0f} minutes. Tell Claude the data is ready.")


if __name__ == "__main__":
    main()
