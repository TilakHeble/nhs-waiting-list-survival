"""Modelling table: 3-month block x provider x specialty x wait interval, with lagged covariates.

Each row carries the events and exposure (person-weeks) in the block, so a Poisson model of events with
log(exposure) as offset is a piecewise-exponential proportional-hazards model. Covariates come only from earlier
blocks, so a fitted model can be used one block ahead.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .lifetable import EDGES, INTERVALS, TOTAL_TF, WIDTH, events_exposure
from .parse import band_cols

BY = ["provider_code", "tf_code"]
PRIOR_WEIGHT = 200.0  # person-weeks of the specialty hazard added when shrinking a trust's own hazard
MID = {iv: (a + b) / 2 for iv, a, b in zip(INTERVALS, EDGES[:-1], EDGES[1:])} | {"104+": 110.0}
NUMERIC = ["log_list", "list_growth", "share_over18", "share_over52", "dta_share", "adm_share", "inflow_ratio",
           "trust_list_growth", "log_rel_own"]


def assign_blocks(months: pd.Series, last: str) -> pd.Series:
    """3-month blocks counted back from `last`: block 0 ends at `last`, block 1 three months earlier, ..."""
    p = pd.PeriodIndex(months, freq="M")
    back = (pd.Period(last, "M") - p).map(lambda x: x.n)
    return -(np.asarray(back) // 3)  # 0 = latest block, -1 earlier, ...


def build(panel: pd.DataFrame) -> pd.DataFrame:
    spec = panel[panel["tf_code"] != TOTAL_TF]
    last = spec["month"].max()
    ee = events_exposure(spec, BY)
    ee["block"] = assign_blocks(ee["month"], last)
    blk = ee.groupby(["block"] + BY + ["interval"], observed=True)[["ev_adm", "ev_non", "events", "exposure"]] \
        .sum().reset_index()
    months = ee.groupby("block")["month"].agg(["min", "max"]).rename(columns={"min": "first", "max": "last"})
    blk = blk.merge(months, left_on="block", right_index=True)
    # rows for the next block (to forecast): same cells as the latest block, outcomes unknown
    nxt = blk[blk["block"] == 0][BY + ["interval"]].copy()
    nxt["block"] = 1
    for c in ["ev_adm", "ev_non", "events", "exposure"]:
        nxt[c] = np.nan
    p_last = pd.Period(last, "M")
    nxt["first"], nxt["last"] = str(p_last + 1), str(p_last + 3)
    blk = pd.concat([blk, nxt], ignore_index=True)
    blk["interval"] = pd.Categorical(blk["interval"], categories=INTERVALS, ordered=True)

    # -- pathway-level covariates at the end of each block (provider x specialty) --
    bands = band_cols(panel.columns)
    over18 = [b for b in bands if int(b[1:4]) >= 18]
    over52 = [b for b in bands if int(b[1:4]) >= 52]
    s = spec.copy()
    s["block"] = assign_blocks(s["month"], last)
    s["n18"] = s[over18].sum(axis=1)
    s["n52"] = s[over52].sum(axis=1)
    end = s[s["month"] == s.groupby("block")["month"].transform("max")]
    inc = end[end.part == "Part_2"].groupby(["block"] + BY)[["total", "n18", "n52"]].sum()
    dta = end[end.part == "Part_2A"].groupby(["block"] + BY)["total"].sum().rename("dta")
    flows = s.pivot_table(index=["block"] + BY, columns="part", values="total_all", aggfunc="sum", fill_value=0)
    cov = inc.join(dta, how="left").join(flows, how="left").fillna(0).reset_index()
    cov["log_list"] = np.log1p(cov["total"])
    cov["share_over18"] = cov["n18"] / cov["total"].clip(lower=1)
    cov["share_over52"] = cov["n52"] / cov["total"].clip(lower=1)
    cov["dta_share"] = (cov["dta"] / cov["total"].clip(lower=1)).clip(upper=1)
    comp = cov.get("Part_1A", 0) + cov.get("Part_1B", 0)
    cov["adm_share"] = cov.get("Part_1A", 0) / np.maximum(comp, 1)
    cov["inflow_ratio"] = np.log((cov.get("Part_3", 0) + 1) / (comp + 1))
    cov = cov.sort_values(BY + ["block"])
    cov["list_growth"] = cov.groupby(BY)["log_list"].diff().fillna(0)
    trust = cov.groupby(["block", "provider_code"])["total"].sum().rename("trust_list").reset_index()
    trust = trust.sort_values(["provider_code", "block"])
    trust["trust_list_growth"] = np.log1p(trust["trust_list"]).groupby(trust["provider_code"]).diff().fillna(0)
    cov = cov.merge(trust[["block", "provider_code", "trust_list_growth"]], on=["block", "provider_code"])

    # -- own hazard over the previous 4 blocks, shrunk towards the specialty hazard --
    blk = blk.sort_values(BY + ["interval", "block"])
    g = blk.groupby(BY + ["interval"], observed=True)
    for c in ["events", "exposure"]:
        blk[f"{c}_4"] = g[c].transform(lambda x: x.fillna(0).shift(1).rolling(4, min_periods=1).sum())
    sp = blk.groupby(["block", "tf_code", "interval"], observed=True)[["events", "exposure"]].sum().reset_index()
    sp = sp.sort_values(["tf_code", "interval", "block"])
    gs = sp.groupby(["tf_code", "interval"], observed=True)
    roll = lambda x: x.shift(1).rolling(4, min_periods=1).sum()  # noqa: E731
    sp["sp_h4"] = gs["events"].transform(roll) / gs["exposure"].transform(roll)
    sp["sp_h4"] = sp["sp_h4"].replace([np.inf, -np.inf], np.nan)
    blk = blk.merge(sp[["block", "tf_code", "interval", "sp_h4"]], on=["block", "tf_code", "interval"], how="left")
    blk["own_h4"] = (blk["events_4"] + PRIOR_WEIGHT * blk["sp_h4"]) / (blk["exposure_4"] + PRIOR_WEIGHT)
    blk["log_rel_own"] = np.log((blk["own_h4"] + 1e-6) / (blk["sp_h4"] + 1e-6))

    # lag covariates one block
    lag = cov[["block"] + BY + [c for c in NUMERIC if c in cov]].copy()
    lag["block"] = lag["block"] + 1
    df = blk.merge(lag, on=["block"] + BY, how="left")
    df["region"] = df["provider_code"].map(
        panel.drop_duplicates("provider_code").set_index("provider_code")["provider_parent_code"])
    df["mid"] = df["interval"].map(MID).astype(float)
    df["qtr"] = pd.PeriodIndex(df["last"], freq="M").quarter
    keep = (df["exposure"] > 0) | (df["block"] == 1)
    df = df[keep & df["sp_h4"].notna() & df["log_list"].notna()].copy()
    return df.reset_index(drop=True)


def p_within(h_by_interval: np.ndarray, t: float = 18) -> float:
    from .lifetable import survival_at
    return 1 - survival_at(h_by_interval, t)


def curve_table(df: pd.DataFrame, hcol: str, keys: list[str]) -> pd.DataFrame:
    """Predicted hazards per interval -> P(treated within 18 / 52 weeks) and median, per keys."""
    from .lifetable import median_wait, survival_at
    piv = df.pivot_table(index=keys, columns="interval", values=hcol, observed=False, aggfunc="first")
    piv = piv.reindex(columns=INTERVALS)
    # intervals with no open pathways are filled from neighbours (no exposure there means little information)
    H = piv.T.ffill().bfill().T.fillna(0).to_numpy()
    out = pd.DataFrame(index=piv.index)
    out["p18"] = [1 - survival_at(h, 18) for h in H]
    out["p52"] = [1 - survival_at(h, 52) for h in H]
    out["median"] = [median_wait(h) for h in H]
    return out.reset_index()


__all__ = ["build", "curve_table", "NUMERIC", "WIDTH", "BY"]
