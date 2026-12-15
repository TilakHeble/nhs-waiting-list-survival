"""Survival quantities from monthly RTT stocks and flows.

Within a month, the person-time that open pathways spend at waits between k and k+1 weeks is the integral of the
number of open pathways in that band. It is approximated by the average of the start-of-month and end-of-month stock
(Part_2 at the previous and current month end) times the weeks in the month. Pathways that ended in the month with a
wait in that band (Part_1A + Part_1B) are the events. Their ratio is a cause-specific hazard rate per week, the
Poisson / piecewise-exponential estimator used for grouped survival data.

Bands are pooled into intervals, inside which the hazard is taken as constant. Survival to week t is
exp(-sum over intervals of hazard x width), and the chance of treatment within t weeks is 1 - survival. Admitted and
non-admitted completions are competing events; their cumulative incidence is the integral of hazard x survival.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .parse import band_cols

# interval edges in weeks; the last interval (104+) is open
EDGES = [0, 1, 2, 4, 6, 8, 10, 12, 14, 16, 18, 22, 26, 30, 39, 52, 65, 78, 104]
INTERVALS = [f"{a}-{b}" for a, b in zip(EDGES[:-1], EDGES[1:])] + ["104+"]
WIDTH = np.array([b - a for a, b in zip(EDGES[:-1], EDGES[1:])] + [np.inf], dtype=float)
TOTAL_TF = "C_999"


def interval_of_band(band: str) -> str:
    if band.endswith("p"):
        return "104+"
    k = int(band[1:4])
    for a, b in zip(EDGES[:-1], EDGES[1:]):
        if a <= k < b:
            return f"{a}-{b}"
    return "104+"


def weeks_in_month(month: str) -> float:
    p = pd.Period(month, "M")
    return p.days_in_month / 7.0


def to_intervals(panel: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Sum week bands into intervals. Returns one row per keys + part with a column per interval."""
    bands = band_cols(panel.columns)
    m = {b: interval_of_band(b) for b in bands}
    out = panel[keys + ["part"]].copy()
    for iv in INTERVALS:
        cols = [b for b in bands if m[b] == iv]
        out[iv] = panel[cols].sum(axis=1)
    return out.groupby(keys + ["part"], as_index=False)[INTERVALS].sum()


def events_exposure(panel: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Long table: month x `by` x interval with admitted, non-admitted and total events and exposure (person-weeks).

    `by` is e.g. ["provider_code", "tf_code"]. Months without a previous month in the panel are dropped.
    """
    keys = ["month"] + by
    iv = to_intervals(panel, keys)
    long = iv.melt(id_vars=keys + ["part"], value_vars=INTERVALS, var_name="interval", value_name="n")
    wide = long.pivot_table(index=keys + ["interval"], columns="part", values="n", aggfunc="sum",
                            fill_value=0).reset_index()
    for p in ["Part_1A", "Part_1B", "Part_2"]:
        if p not in wide:
            wide[p] = 0
    wide = wide.rename(columns={"Part_1A": "ev_adm", "Part_1B": "ev_non", "Part_2": "stock_end"})
    # stock at the start of the month = previous month's end stock
    prev = wide[keys + ["interval", "stock_end"]].copy()
    prev["month"] = (pd.PeriodIndex(prev["month"], freq="M") + 1).astype(str)
    prev = prev.rename(columns={"stock_end": "stock_start"})
    wide = wide.merge(prev, on=keys + ["interval"], how="left")
    first = wide["month"].min()
    wide = wide[wide["month"] != first].copy()
    wide["stock_start"] = wide["stock_start"].fillna(0)
    wide["wk"] = wide["month"].map({m: weeks_in_month(m) for m in wide["month"].unique()})
    wide["exposure"] = 0.5 * (wide["stock_start"] + wide["stock_end"]) * wide["wk"]
    wide["events"] = wide["ev_adm"] + wide["ev_non"]
    wide["interval"] = pd.Categorical(wide["interval"], categories=INTERVALS, ordered=True)
    cols = keys + ["interval", "ev_adm", "ev_non", "events", "stock_start", "stock_end", "exposure"]
    return wide[cols].sort_values(keys + ["interval"]).reset_index(drop=True)


def hazards(ee: pd.DataFrame, by: list[str], event: str = "events") -> pd.DataFrame:
    """Pool events and exposure over whatever is not in `by` (+ interval); return hazard per week."""
    g = ee.groupby(by + ["interval"], observed=True)[[event, "exposure"]].sum().reset_index()
    g["hazard"] = np.where(g["exposure"] > 0, g[event] / g["exposure"].where(g["exposure"] > 0), np.nan)
    return g


def survival_from_hazard(h: np.ndarray) -> np.ndarray:
    """Hazards per week for the closed intervals (length 18) -> survival at each interval's end."""
    h = np.nan_to_num(np.asarray(h, dtype=float)[: len(WIDTH) - 1])
    return np.exp(-np.cumsum(h * WIDTH[: len(h)]))


def survival_at(h: np.ndarray, t: float) -> float:
    """Survival at t weeks (t <= 104) from piecewise-constant hazards."""
    h = np.nan_to_num(np.asarray(h, dtype=float)[: len(WIDTH) - 1])
    H = 0.0
    for a, b, lam in zip(EDGES[:-1], EDGES[1:], h):
        if t <= a:
            break
        H += lam * (min(t, b) - a)
    return float(np.exp(-H))


def median_wait(h: np.ndarray) -> float:
    """Week at which survival falls to 0.5 (np.inf if not within 104 weeks)."""
    h = np.nan_to_num(np.asarray(h, dtype=float)[: len(WIDTH) - 1])
    H = 0.0
    target = np.log(2)
    for a, b, lam in zip(EDGES[:-1], EDGES[1:], h):
        seg = lam * (b - a)
        if H + seg >= target and lam > 0:
            return a + (target - H) / lam
        H += seg
    return np.inf


def cumulative_incidence(h_adm: np.ndarray, h_non: np.ndarray, t: float) -> tuple[float, float]:
    """Competing risks: probability of admitted / non-admitted completion by week t (exact for constant hazards)."""
    h_adm = np.nan_to_num(np.asarray(h_adm, dtype=float)[: len(WIDTH) - 1])
    h_non = np.nan_to_num(np.asarray(h_non, dtype=float)[: len(WIDTH) - 1])
    S, ca, cn = 1.0, 0.0, 0.0
    for a, b, la, ln in zip(EDGES[:-1], EDGES[1:], h_adm, h_non):
        if t <= a:
            break
        w = min(t, b) - a
        lt = la + ln
        if lt > 0:
            p = S * (1 - np.exp(-lt * w))
            ca += p * la / lt
            cn += p * ln / lt
            S *= np.exp(-lt * w)
    return ca, cn
