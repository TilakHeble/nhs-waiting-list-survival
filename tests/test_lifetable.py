import numpy as np
import pandas as pd

from rttsurv.lifetable import (EDGES, INTERVALS, cumulative_incidence, events_exposure, interval_of_band,
                               median_wait, survival_at)


def test_intervals():
    assert interval_of_band("w000") == "0-1"
    assert interval_of_band("w017") == "16-18"
    assert interval_of_band("w103") == "78-104"
    assert interval_of_band("w104p") == "104+"
    assert len(INTERVALS) == len(EDGES)


def test_constant_hazard_matches_exponential():
    lam = 0.05
    h = np.full(len(INTERVALS), lam)
    assert np.isclose(survival_at(h, 18), np.exp(-lam * 18))
    assert np.isclose(median_wait(h), np.log(2) / lam)


def test_competing_risks_add_up():
    ha, hn = np.full(19, 0.01), np.full(19, 0.03)
    a, n = cumulative_incidence(ha, hn, 18)
    assert np.isclose(a + n, 1 - np.exp(-0.04 * 18))
    assert np.isclose(n / a, 3)


def test_events_exposure_uses_start_and_end_stock():
    bands = {f"w{k:03d}": 0 for k in range(104)} | {"w104p": 0}
    rows = []
    for month, stock in [("2025-01", 100), ("2025-02", 300)]:
        rows.append({"month": month, "g": "x", "part": "Part_2", **bands, "w000": stock})
        rows.append({"month": month, "g": "x", "part": "Part_1B", **bands, "w000": 10})
    ee = events_exposure(pd.DataFrame(rows), ["g"])
    r = ee[ee.interval == "0-1"].iloc[0]
    assert r.month == "2025-02" and r.events == 10
    assert np.isclose(r.exposure, 200 * 28 / 7)
