"""Small precomputed tables for the dashboard (app/data). Run after rttsurv.run.

    PYTHONPATH=src python -m rttsurv.app_data
"""
from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
REP = ROOT / "reports"
OUT = ROOT / "app" / "data"
COPY = ["national_by_year.csv", "national_survival_curves.csv", "flow_balance.csv", "specialty_competing_risks.csv",
        "model_scores.csv", "hazard_ratios.csv", "deviance_by_block.csv"]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    panel = pd.read_parquet(ROOT / "data" / "processed" / "rtt_panel.parquet",
                            columns=["month", "provider_code", "provider_name", "provider_parent_name"])
    names = panel.sort_values("month").drop_duplicates("provider_code", keep="last").set_index("provider_code")
    fc = pd.read_csv(REP / "forecast_next_quarter.csv")
    fc = fc.drop(columns=["provider_name", "provider_parent_name"]).join(
        names[["provider_name", "provider_parent_name"]], on="provider_code")
    fc["provider_name"] = fc["provider_name"].str.title().str.replace("Nhs", "NHS").str.replace(" And ", " and ")
    fc["icb"] = (fc["provider_parent_name"].str.title().str.replace("Nhs ", "NHS ")
                 .str.replace(" Integrated Care Board", " ICB").str.replace(" And ", " and "))
    fc["specialty"] = fc["specialty"].str.replace(r" Service$", "", regex=True)
    fc = fc.drop(columns=["provider_parent_name"])
    fc.to_parquet(OUT / "forecast.parquet", index=False)
    hz = pd.read_parquet(REP / "forecast_hazards.parquet")[["provider_code", "tf_code", "interval", "h_E", "h_A"]]
    hz["interval"] = hz["interval"].astype(str)
    hz.to_parquet(OUT / "hazards.parquet", index=False)
    for f in COPY:
        shutil.copy(REP / f, OUT / f)
    print(f"Wrote {len(fc):,} trust-specialty forecasts and {len(COPY)} tables to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
