"""Part 2 pipeline: life tables, hazard models, validation and the next-quarter forecast.

    PYTHONPATH=src python -m rttsurv.run

Writes tables to reports/ and the modelling table to data/processed/model_table.parquet.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from .features import BY, build, curve_table
from .lifetable import INTERVALS, TOTAL_TF, cumulative_incidence, events_exposure, hazards, median_wait, survival_at
from .models import NAMES, GLMHazard, LGBMHazard, fit_all, poisson_deviance, predict_all, prep, split
from .parse import fix_totals

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed"
REP = ROOT / "reports"


def national(panel: pd.DataFrame) -> dict[str, pd.DataFrame]:
    nat = panel[panel.tf_code == TOTAL_TF].copy()
    nat["eng"] = "England"
    num = [c for c in nat.columns if c.startswith("w") or c in ("total", "total_all")]
    nat = nat.groupby(["month", "eng", "part"], as_index=False)[num].sum()
    ee = events_exposure(nat, ["eng"])
    ee["year"] = ee["month"].str[:4]

    rows, curves = [], []
    for y, g in ee.groupby("year"):
        h = hazards(g, ["year"]).hazard.to_numpy()
        ha = hazards(g, ["year"], "ev_adm").hazard.to_numpy()
        hn = hazards(g, ["year"], "ev_non").hazard.to_numpy()
        a18, n18 = cumulative_incidence(ha, hn, 18)
        rows.append(dict(year=y, months=g.month.nunique(), p18=1 - survival_at(h, 18), p52=1 - survival_at(h, 52),
                         median_weeks=median_wait(h), cif18_admitted=a18, cif18_non_admitted=n18))
        for t in range(0, 105):
            curves.append(dict(year=y, week=t, survival=survival_at(h, t)))

    tot = nat.pivot_table(index="month", columns="part", values="total_all", aggfunc="sum")
    flow = pd.DataFrame({
        "waiting": tot["Part_2"], "clock_starts": tot["Part_3"],
        "completed_admitted": tot["Part_1A"], "completed_non_admitted": tot["Part_1B"]})
    flow["removed_unreported"] = (flow["waiting"].shift(1) + flow["clock_starts"] - flow["completed_admitted"]
                                  - flow["completed_non_admitted"] - flow["waiting"])
    flow["unreported_per_100_completions"] = 100 * flow["removed_unreported"] / (
        flow["completed_admitted"] + flow["completed_non_admitted"])
    return {"national_by_year": pd.DataFrame(rows), "national_survival_curves": pd.DataFrame(curves),
            "flow_balance": flow.reset_index()}


def specialty_tables(ee_spec: pd.DataFrame, names: dict) -> pd.DataFrame:
    """Competing-risks summary by specialty over the latest 12 months."""
    last12 = sorted(ee_spec.month.unique())[-12:]
    g = ee_spec[ee_spec.month.isin(last12)]
    rows = []
    for tf, s in g.groupby("tf_code"):
        h = hazards(s, ["tf_code"]).set_index("interval").reindex(INTERVALS).hazard.to_numpy()
        ha = hazards(s, ["tf_code"], "ev_adm").set_index("interval").reindex(INTERVALS).hazard.to_numpy()
        hn = hazards(s, ["tf_code"], "ev_non").set_index("interval").reindex(INTERVALS).hazard.to_numpy()
        a18, n18 = cumulative_incidence(ha, hn, 18)
        a52, n52 = cumulative_incidence(ha, hn, 52)
        rows.append(dict(tf_code=tf, specialty=names.get(tf, tf), p18=1 - survival_at(h, 18),
                         p52=1 - survival_at(h, 52), median_weeks=median_wait(h), cif18_admitted=a18,
                         cif18_non_admitted=n18, cif52_admitted=a52, cif52_non_admitted=n52))
    return pd.DataFrame(rows).sort_values("p18")


def evaluate(pred: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    scores = []
    base = None
    # observed P18 per provider x specialty x block, where the first 18 weeks are well observed
    obs = pred.assign(h_obs=pred.events / pred.exposure)
    first18 = obs[obs.interval.astype(str).isin(INTERVALS[:10])]
    ok = first18.groupby(BY + ["block"]).agg(e=("exposure", "sum"), n=("exposure", lambda x: (x > 0).sum()))
    ok = ok[(ok.e >= 2000) & (ok.n == 10)].index
    cells = obs.set_index(BY + ["block"]).loc[ok].reset_index()
    o = curve_table(cells, "h_obs", BY + ["block"]).rename(columns={"p18": "p18_obs", "p52": "p52_obs",
                                                                  "median": "median_obs"})
    w = cells.groupby(BY + ["block"])["exposure"].sum().rename("w").reset_index()
    p18_all = o.merge(w, on=BY + ["block"])
    for k in "ABCDE":
        mu = pred[f"h_{k}"] * pred["exposure"]
        dev = poisson_deviance(pred["events"], mu)
        base = dev if k == "A" else base
        c = curve_table(cells, f"h_{k}", BY + ["block"]).rename(columns={"p18": f"p18_{k}"})
        p18_all = p18_all.merge(c[BY + ["block", f"p18_{k}"]], on=BY + ["block"])
        err = (p18_all[f"p18_{k}"] - p18_all["p18_obs"]).abs()
        scores.append(dict(model=k, name=NAMES[k], deviance_millions=dev / 1e6,
                           deviance_vs_specialty=1 - dev / base, predicted_over_observed=mu.sum() / pred.events.sum(),
                           p18_mae_points=100 * np.average(err, weights=p18_all["w"]),
                           p18_within_5_points=np.average(err <= 0.05, weights=p18_all["w"])))
    by_block = []
    for b, g in pred.groupby("block"):
        for k in "ABE":
            by_block.append(dict(block=b, first=g["first"].iloc[0], last=g["last"].iloc[0], model=k,
                                 deviance_millions=poisson_deviance(g.events, g[f"h_{k}"] * g.exposure) / 1e6))
    return pd.DataFrame(scores), pd.DataFrame(by_block)


def main() -> None:
    t0 = time.time()
    REP.mkdir(exist_ok=True)
    panel = fix_totals(pd.read_parquet(DATA / "rtt_panel.parquet"))
    names = panel.drop_duplicates("tf_code").set_index("tf_code")["tf_name"].to_dict()
    pnames = panel.drop_duplicates("provider_code").set_index("provider_code")[
        ["provider_name", "provider_parent_name"]]

    print("National life tables and flow balance...")
    for k, v in national(panel).items():
        v.to_csv(REP / f"{k}.csv", index=False)

    print("Specialty competing risks...")
    ee_spec = events_exposure(panel[panel.tf_code != TOTAL_TF], ["tf_code"])
    specialty_tables(ee_spec, names).to_csv(REP / "specialty_competing_risks.csv", index=False)

    print("Building the modelling table (a few minutes)...")
    df = build(panel)
    df.to_parquet(DATA / "model_table.parquet", index=False)
    df = prep(df)
    hist, future = df[df.block <= 0], df[df.block == 1]
    train, test = split(hist)
    print(f"  train {len(train):,} rows, test {len(test):,} rows ({time.time() - t0:.0f}s)")

    print("Fitting models...")
    models = fit_all(train)
    pred = predict_all(models, test)
    scores, by_block = evaluate(pred)
    scores.to_csv(REP / "model_scores.csv", index=False)
    by_block.to_csv(REP / "deviance_by_block.csv", index=False)
    print(scores.round(3).to_string(index=False))

    hr = models["C"].hazard_ratios().rename("hazard_ratio_per_sd").reset_index().rename(columns={"index": "covariate"})
    hr.to_csv(REP / "hazard_ratios.csv", index=False)
    imp = pd.Series(models["E"].m.booster_.feature_importance("gain"), index=LGBMHazard.FEATS)
    (imp / imp.sum()).sort_values(ascending=False).rename("gain_share").to_csv(REP / "lgbm_importance.csv")

    print("Refitting on all history and forecasting the next quarter...")
    full = LGBMHazard(n_estimators=models["E"].m.n_estimators).fit(hist)
    glm = GLMHazard().fit(hist)
    future = future.assign(h_E=full.hazard(future), h_C=glm.hazard(future), h_B=future["own_h4"],
                           h_A=future["sp_h4"])
    fc = curve_table(future, "h_E", BY).merge(
        curve_table(future, "h_B", BY).rename(columns={"p18": "p18_last_year", "p52": "p52_last_year",
                                                      "median": "median_last_year"}), on=BY)
    fc = fc.merge(curve_table(future, "h_A", BY).rename(columns={"p18": "p18_england", "p52": "p52_england",
                                                                "median": "median_england"}), on=BY)
    lst = panel[(panel.month == panel.month.max()) & (panel.part == "Part_2") & (panel.tf_code != TOTAL_TF)]
    fc = fc.merge(lst.groupby(BY)["total"].sum().rename("waiting_now").reset_index(), on=BY, how="left")
    fc = fc.join(pnames, on="provider_code")
    fc["specialty"] = fc["tf_code"].map(names)
    fc["forecast_period"] = f"{future['first'].iloc[0]} to {future['last'].iloc[0]}"
    fc.to_csv(REP / "forecast_next_quarter.csv", index=False)
    future[BY + ["interval", "h_E", "h_C", "h_B", "h_A"]].to_parquet(REP / "forecast_hazards.parquet", index=False)
    pred[BY + ["block", "interval", "events", "exposure", "h_A", "h_B", "h_C", "h_D", "h_E"]].to_parquet(
        DATA / "test_predictions.parquet", index=False)
    print(f"\nDone in {(time.time() - t0) / 60:.1f} minutes. Tables in reports/.")


if __name__ == "__main__":
    main()
