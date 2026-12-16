"""How long will I wait? NHS England waiting list survival dashboard."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rttsurv.lifetable import INTERVALS, survival_at  # noqa: E402

D = Path(__file__).parent / "data"
BLUE, GREY, RED = "#1f4e79", "#9aa5b1", "#c0504d"

st.set_page_config(page_title="How long will I wait? NHS waiting list survival", layout="wide")


@st.cache_data
def load():
    fc = pd.read_parquet(D / "forecast.parquet")
    hz = pd.read_parquet(D / "hazards.parquet")
    t = {f.stem: pd.read_csv(f) for f in D.glob("*.csv")}
    return fc, hz, t


fc, hz, T = load()
PERIOD = fc["forecast_period"].iloc[0]
pfirst, plast = [pd.Period(x, "M").strftime("%B %Y") for x in PERIOD.split(" to ")]


def curve(h: np.ndarray, weeks=range(0, 105)) -> np.ndarray:
    return np.array([1 - survival_at(h, w) for w in weeks])


def hazards_for(code: str, tf: str, col: str) -> np.ndarray:
    s = hz[(hz.provider_code == code) & (hz.tf_code == tf)].set_index("interval")[col].reindex(INTERVALS)
    return s.ffill().bfill().fillna(0).to_numpy()


def pct(x):
    return "n/a" if pd.isna(x) else f"{100 * x:.0f}%"


def weeks(x):
    return "over 104" if not np.isfinite(x) else f"{x:.0f}"


st.title("How long will I wait?")
st.markdown(
    f"Survival analysis of the NHS England waiting list (Referral to Treatment statistics, April 2022 to "
    f"October 2026). Forecast for patients waiting in **{pfirst} to {plast}**.")

tab1, tab2, tab3, tab4 = st.tabs(["Trust and specialty", "Compare trusts", "England trends", "Model performance"])

# ---------------------------------------------------------------- 1
with tab1:
    c1, c2 = st.columns([1, 2])
    specs = sorted(fc.specialty.unique())
    spec = c1.selectbox("Specialty", specs, index=specs.index("Trauma and Orthopaedic"))
    sub = fc[(fc.specialty == spec) & (fc.waiting_now >= 50)].sort_values("provider_name")
    default = sub.waiting_now.idxmax()
    names = sub.provider_name.tolist()
    prov = c2.selectbox("Trust or hospital", names, index=names.index(sub.loc[default, "provider_name"]),
                        help="Providers with at least 50 patients waiting in this specialty.")
    r = sub[sub.provider_name == prov].iloc[0]

    m = st.columns(4)
    m[0].metric("Treated within 18 weeks", pct(r.p18), f"{100 * (r.p18 - r.p18_england):+.0f} pts vs England")
    m[1].metric("Treated within 52 weeks", pct(r.p52), f"{100 * (r.p52 - r.p52_england):+.0f} pts vs England")
    m[2].metric("Median wait (weeks)", weeks(r["median"]),
                help=f"England, same specialty: {weeks(r.median_england)} weeks")
    m[3].metric("Waiting now (October 2026)", f"{int(r.waiting_now):,}", help=r.icb)
    st.caption(f"{prov} · {r.icb} · England median for {spec}: {weeks(r.median_england)} weeks")

    w = np.arange(0, 105)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=w, y=curve(hazards_for(r.provider_code, r.tf_code, "h_A")), name="England",
                             line=dict(color=GREY, dash="dash")))
    fig.add_trace(go.Scatter(x=w, y=curve(hazards_for(r.provider_code, r.tf_code, "h_E")), name=prov,
                             line=dict(color=BLUE, width=3)))
    for x in (18, 52):
        fig.add_vline(x=x, line=dict(color="lightgrey", width=1))
    fig.update_layout(height=420, margin=dict(l=10, r=10, t=30, b=10), yaxis=dict(range=[0, 1], tickformat=".0%"),
                      xaxis_title="Weeks since referral", yaxis_title="Chance treated or discharged",
                      legend=dict(orientation="h", y=1.08), hovermode="x unified")
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "Chance that a referral is completed (treated, or seen and discharged) by each week, from the LightGBM "
        "hazard model. It describes referrals in general at this trust, not any one patient, whose wait depends on "
        "clinical priority. Not medical advice: ask your GP or the hospital about your own referral.")

# ---------------------------------------------------------------- 2
with tab2:
    c1, c2, c3 = st.columns([1, 1, 1])
    spec2 = c1.selectbox("Specialty ", specs, index=specs.index(spec))
    icbs = ["All of England"] + sorted(fc.icb.dropna().unique())
    icb = c2.selectbox("Integrated care board", icbs)
    minw = c3.slider("At least this many waiting", 0, 5000, 1000, step=250)
    s = fc[(fc.specialty == spec2) & (fc.waiting_now >= max(minw, 50))]
    if icb != "All of England":
        s = s[s.icb == icb]
    s = s.sort_values("p18")
    if s.empty:
        st.info("No providers match. Lower the minimum list size.")
    else:
        eng = s.p18_england.iloc[0]
        fig = go.Figure(go.Bar(x=s.p18, y=s.provider_name, orientation="h",
                               marker_color=np.where(s.p18 < eng, RED, BLUE),
                               customdata=np.c_[s.waiting_now, s["median"].round(0)],
                               hovertemplate="%{y}<br>%{x:.0%} within 18 weeks<br>%{customdata[0]:,} waiting"
                                             "<br>median %{customdata[1]} weeks<extra></extra>"))
        fig.add_vline(x=eng, line=dict(color="black", dash="dash"), annotation_text=f"England {eng:.0%}",
                      annotation_position="top")
        fig.update_layout(height=max(300, 22 * len(s)), margin=dict(l=10, r=10, t=40, b=10),
                          xaxis=dict(range=[0, 1], tickformat=".0%", title="Chance of completion within 18 weeks"))
        st.plotly_chart(fig, width="stretch")
        st.dataframe(
            s.sort_values("p18", ascending=False)[["provider_name", "icb", "waiting_now", "p18", "p52", "median"]]
            .rename(columns={"provider_name": "Provider", "icb": "ICB", "waiting_now": "Waiting now",
                             "p18": "Within 18 weeks", "p52": "Within 52 weeks", "median": "Median weeks"})
            .style.format({"Within 18 weeks": "{:.0%}", "Within 52 weeks": "{:.0%}", "Median weeks": "{:.1f}",
                           "Waiting now": "{:,}"}),
            hide_index=True, width="stretch")

# ---------------------------------------------------------------- 3
with tab3:
    ny = T["national_by_year"]
    c = T["national_survival_curves"]
    c1, c2 = st.columns(2)
    fig = go.Figure()
    for y, g in c.groupby("year"):
        fig.add_trace(go.Scatter(x=g.week, y=1 - g.survival, name=str(y)))
    fig.update_layout(title="Chance of completion by weeks since referral, England", height=380,
                      yaxis=dict(tickformat=".0%", range=[0, 1]), xaxis_title="Weeks", margin=dict(t=50))
    c1.plotly_chart(fig, width="stretch")
    c1.dataframe(ny.assign(year=ny.year.astype(str))[["year", "p18", "p52", "median_weeks"]]
                 .rename(columns={"year": "Year", "p18": "Within 18 weeks", "p52": "Within 52 weeks",
                                  "median_weeks": "Median weeks"})
                 .style.format({"Within 18 weeks": "{:.1%}", "Within 52 weeks": "{:.1%}", "Median weeks": "{:.1f}"}),
                 hide_index=True, width="stretch")
    sc = T["specialty_competing_risks"]
    sc = sc[~sc.specialty.str.startswith("Other")].sort_values("p18")
    sc["label"] = sc.specialty.str.replace(r" Service$", "", regex=True)
    fig = go.Figure()
    fig.add_trace(go.Bar(y=sc.label, x=sc.cif18_non_admitted, orientation="h", name="Non-admitted (clinic / discharge)",
                         marker_color="#7aa6c2"))
    fig.add_trace(go.Bar(y=sc.label, x=sc.cif18_admitted, orientation="h", name="Admitted (operation / day case)",
                         marker_color=BLUE))
    fig.update_layout(barmode="stack", title="Completion within 18 weeks by specialty (last 12 months)", height=560,
                      xaxis=dict(tickformat=".0%", range=[0, 1]), legend=dict(orientation="h", y=-0.12),
                      margin=dict(t=50))
    c2.plotly_chart(fig, width="stretch")
    fb = T["flow_balance"].dropna()
    fig = go.Figure(go.Scatter(x=pd.PeriodIndex(fb.month, freq="M").to_timestamp(),
                               y=fb.unreported_per_100_completions, line=dict(color=BLUE)))
    fig.update_layout(title="Pathways leaving the list without a reported completion, per 100 completions",
                      height=300, margin=dict(t=50))
    st.plotly_chart(fig, width="stretch")
    st.caption("Last month's list + new referrals - reported completions - this month's list. Mostly validation "
               "(patients who no longer need treatment).")

# ---------------------------------------------------------------- 4
with tab4:
    ms = T["model_scores"]
    st.markdown("Scored on **November 2025 to October 2026**, never seen in training. Every prediction is a hazard "
                "for one provider, specialty, wait interval and quarter.")
    st.dataframe(ms[["name", "deviance_millions", "deviance_vs_specialty", "p18_mae_points", "p18_within_5_points",
                     "predicted_over_observed"]]
                 .rename(columns={"name": "Model", "deviance_millions": "Poisson deviance (M)",
                                  "deviance_vs_specialty": "Better than England curve",
                                  "p18_mae_points": "18-week error (points)",
                                  "p18_within_5_points": "Within 5 points",
                                  "predicted_over_observed": "Predicted / observed completions"})
                 .style.format({"Poisson deviance (M)": "{:.2f}", "Better than England curve": "{:.0%}",
                                "18-week error (points)": "{:.1f}", "Within 5 points": "{:.0%}",
                                "Predicted / observed completions": "{:.2f}"}),
                 hide_index=True, width="stretch")
    c1, c2 = st.columns(2)
    hr = T["hazard_ratios"]
    label = {"log_list": "Waiting list size", "list_growth": "List growing last quarter",
             "share_over18": "Share of list over 18 weeks", "share_over52": "Share over 52 weeks",
             "dta_share": "Share awaiting admission", "adm_share": "Share of completions admitted",
             "inflow_ratio": "Referrals relative to completions", "trust_list_growth": "Whole-trust list growth",
             "log_rel_own": "Trust's own recent speed"}
    hr = hr.assign(label=hr.covariate.map(label)).sort_values("hazard_ratio_per_sd")
    fig = go.Figure(go.Bar(x=hr.hazard_ratio_per_sd - 1, base=1, y=hr.label, orientation="h",
                           marker_color=np.where(hr.hazard_ratio_per_sd < 1, RED, BLUE)))
    fig.add_vline(x=1, line=dict(color="black"))
    fig.update_layout(title="Hazard ratios per standard deviation (proportional hazards GLM)", height=380,
                      margin=dict(t=50))
    c1.plotly_chart(fig, width="stretch")
    db = T["deviance_by_block"]
    nm = {"A": "England specialty curve", "B": "Trust life table", "E": "LightGBM"}
    fig = go.Figure()
    for k, g in db.groupby("model"):
        fig.add_trace(go.Scatter(x=g["first"] + " to " + g["last"], y=g.deviance_millions, name=nm[k],
                                 mode="lines+markers"))
    fig.update_layout(title="Error by test quarter", yaxis=dict(rangemode="tozero", title="Deviance (M)"),
                      height=380, margin=dict(t=50), legend=dict(orientation="h", y=-0.2))
    c2.plotly_chart(fig, width="stretch")

st.divider()
st.caption("Data: NHS England Referral to Treatment waiting times, Open Government Licence v3.0. "
           "Code: github.com/TilakHeble/nhs-waiting-list-survival")
