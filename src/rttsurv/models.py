"""Hazard models for time to treatment, validated one block ahead.

All models predict a hazard per week for a provider x specialty x wait interval in a 3-month block:

    A  specialty life table       England hazard for the specialty and interval over the previous year
    B  trust life table           the trust's own hazard over the previous year, shrunk towards A
    C  proportional hazards GLM   piecewise-exponential Poisson model: baseline hazard per specialty x interval,
                                  times exp(covariates); coefficients are log hazard ratios, as in a Cox model
    D  spline GLM (GAM-style)     as C, with penalised spline terms for the covariates
    E  LightGBM                   Poisson gradient boosting with log(exposure) as offset

Scored on the last four blocks (November 2025 to October 2026), never seen in training.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import PoissonRegressor
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

from .features import NUMERIC

TEST_BLOCKS = [-3, -2, -1, 0]
CLIP = {"list_growth": (-1, 1), "trust_list_growth": (-0.5, 0.5), "inflow_ratio": (-2, 2), "log_rel_own": (-3, 3)}


def split(df: pd.DataFrame):
    train = df[(df.block < min(TEST_BLOCKS)) & (df.block > df.block.min())]
    test = df[df.block.isin(TEST_BLOCKS)]
    return train, test


def prep(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c, (lo, hi) in CLIP.items():
        df[c] = df[c].clip(lo, hi)
    df["tf_iv"] = df["tf_code"].astype(str) + "|" + df["interval"].astype(str)
    df["log_sp_h4"] = np.log(df["sp_h4"])
    return df


def poisson_deviance(y, mu) -> float:
    y, mu = np.asarray(y, float), np.clip(np.asarray(mu, float), 1e-12, None)
    t = np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu), 0.0)
    return float(2 * np.sum(t - (y - mu)))


class GLMHazard:
    """Piecewise-exponential PH model fitted as Poisson regression of event rates weighted by exposure."""

    def __init__(self, splines: bool = False, alpha: float = 1e-4):
        self.splines, self.alpha = splines, alpha

    def _design(self, df, fit=False):
        if fit:
            self.ohe = OneHotEncoder(handle_unknown="ignore", min_frequency=20).fit(df[["tf_iv", "region", "qtr"]])
            self.sc = StandardScaler().fit(df[NUMERIC])
            if self.splines:
                self.spl = SplineTransformer(n_knots=5, degree=3, include_bias=False).fit(self.sc.transform(df[NUMERIC]))
        Z = self.sc.transform(df[NUMERIC])
        num = self.spl.transform(Z) if self.splines else Z
        return sp.hstack([self.ohe.transform(df[["tf_iv", "region", "qtr"]]), sp.csr_matrix(num)]).tocsr()

    def fit(self, df):
        X = self._design(df, fit=True)
        rate = df["events"] / df["exposure"]
        self.m = PoissonRegressor(alpha=self.alpha, max_iter=1000, tol=1e-6)
        self.m.fit(X, rate, sample_weight=df["exposure"])
        return self

    def hazard(self, df):
        return self.m.predict(self._design(df))

    def hazard_ratios(self) -> pd.Series:
        """Hazard ratio for a one-standard-deviation increase in each covariate (linear model only)."""
        k = len(NUMERIC)
        return pd.Series(np.exp(self.m.coef_[-k:]), index=NUMERIC)


class LGBMHazard:
    FEATS = NUMERIC + ["mid", "qtr", "log_sp_h4", "tf_code", "region"]

    def __init__(self, **params):
        self.params = dict(objective="poisson", learning_rate=0.05, num_leaves=63, min_child_samples=200,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                           n_estimators=3000, verbose=-1, n_jobs=2) | params

    def _X(self, df):
        X = df[self.FEATS].copy()
        for c in ["tf_code", "region"]:
            X[c] = pd.Categorical(X[c], categories=self.cats[c])
        return X

    def fit(self, df, valid=None):
        import lightgbm as lgb
        self.cats = {c: sorted(df[c].astype(str).unique()) for c in ["tf_code", "region"]}
        self.m = lgb.LGBMRegressor(**self.params)
        kw = {}
        if valid is not None:
            kw = dict(eval_set=[(self._X(valid), valid["events"])], eval_init_score=[np.log(valid["exposure"])],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
        self.m.fit(self._X(df), df["events"], init_score=np.log(df["exposure"]), **kw)
        return self

    def hazard(self, df):
        return np.exp(self.m.predict(self._X(df), raw_score=True))


def fit_all(train: pd.DataFrame, valid_blocks=(-5, -4)):
    tr_in = train[~train.block.isin(valid_blocks)]
    va = train[train.block.isin(valid_blocks)]
    lgbm = LGBMHazard().fit(tr_in, va)
    best = lgbm.m.best_iteration_ or lgbm.params["n_estimators"]
    return {
        "C": GLMHazard(splines=False).fit(train),
        "D": GLMHazard(splines=True).fit(train),
        "E": LGBMHazard(n_estimators=best).fit(train),
    }


def predict_all(models: dict, df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["h_A"] = df["sp_h4"]
    out["h_B"] = df["own_h4"]
    for k, m in models.items():
        out[f"h_{k}"] = m.hazard(df)
    return out


NAMES = {"A": "Specialty life table", "B": "Trust life table (shrunk)", "C": "Proportional hazards GLM",
         "D": "Spline GLM (GAM-style)", "E": "LightGBM (Poisson)"}
