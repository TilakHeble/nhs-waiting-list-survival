# How long will I wait? Survival analysis of the NHS England waiting list

[![tests](https://github.com/TilakHeble/nhs-waiting-list-survival/actions/workflows/tests.yml/badge.svg)](https://github.com/TilakHeble/nhs-waiting-list-survival/actions/workflows/tests.yml)
[![Streamlit app](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://nhs-waiting-list-survival.streamlit.app/)
![Python](https://img.shields.io/badge/python-3.11-blue)
![Licence: MIT](https://img.shields.io/badge/licence-MIT-green)

**Live dashboard: https://nhs-waiting-list-survival.streamlit.app/**

About 7 million treatment pathways are open on the NHS England waiting list. The headline statistic, the share waiting
under 18 weeks, describes the people **still waiting**. It does not answer the question patients, GPs and planners
actually ask: **once referred, how long until treatment, and how likely is it to happen within 18 weeks?**

That is a **time-to-event** question, and survival analysis is the right tool. The monthly Referral-to-Treatment (RTT)
statistics give, for every trust and specialty, how long each completed pathway had waited when it ended (the
**events**) and how long each open pathway has waited so far (**right-censored** observations), in one-week bands.
This project turns them into life tables and hazard models:

* **Time to treatment** by trust and specialty: median wait, chance of treatment within 18 / 52 weeks.
* **Competing risks:** treatment as an inpatient or day case (admitted) versus in outpatients or discharge
  (non-admitted).
* **Discrete-time hazard models** (GLM, GAM, gradient boosting) explaining why waits differ, validated through time.

Who would use it: NHS trusts and ICBs (capacity planning, where to send patients), GP referral support,
and patients choosing where to be treated.

**[Live dashboard](https://nhs-waiting-list-survival.streamlit.app/)** ·
[Executive summary](docs/executive_summary.md) · [Model card](docs/model_card.md) · [Data card](docs/data_card.md)

## Results

Validated on November 2025 to October 2026, never seen in training (trust x specialty x wait interval x quarter):

| Model | Poisson deviance | vs specialty curve | 18-week probability error |
|---|---|---|---|
| Specialty life table (England) | 8.93 M | | 12.1 points |
| Trust life table (shrunk) | 4.29 M | -52% | 5.2 points |
| Proportional hazards GLM | 4.96 M | -44% | 5.8 points |
| Spline GLM (GAM-style) | 5.08 M | -43% | 6.0 points |
| **LightGBM (Poisson, exposure offset)** | **3.65 M** | **-59%** | **5.0 points** |

* A new referral in England has had a **57% chance of completing within 18 weeks** every year since 2022; the chance
  within 52 weeks rose from 86% to 92%.
* **Neurology, oral surgery and ENT** are slowest (40-45% within 18 weeks). Only 11% of trauma and orthopaedic
  referrals end in an operation within 18 weeks.
* About **17 pathways leave the list unreported per 100 reported completions** (validation).
* Backlog predicts slowness: a higher share of the list past 18 weeks, a growing list and referrals outpacing
  completions all lower the hazard of treatment by 10-13% per standard deviation; a trust's recent speed persists.

## Data

[NHS England RTT waiting times](https://www.england.nhs.uk/statistics/statistical-work-areas/rtt-waiting-times/),
monthly full CSV extracts (Open Government Licence v3.0), April 2022 onwards. For each provider, treatment function
(specialty) and pathway type, counts by one-week band of time waited, 0 to 104+ weeks:

| RTT part | Meaning | Survival role |
|---|---|---|
| Part_1A | completed, admitted | event (treatment) |
| Part_1B | completed, non-admitted | event (competing type) |
| Part_2 | incomplete, still waiting | censored |
| Part_2A | incomplete, decision to admit | censored, sub-group |
| Part_3 | new clock starts | entries to risk |

See the [data card](docs/data_card.md).

## Dashboard

Live at **https://nhs-waiting-list-survival.streamlit.app/**

* **Trust and specialty:** chance of treatment within 18 and 52 weeks, median wait and the full waiting curve for
  November 2026 to January 2027, against England.
* **Compare trusts:** every provider in a specialty ranked, filterable by integrated care board and list size.
* **England trends:** survival curves by year, competing risks by specialty, unreported removals.
* **Model performance:** validation scores, hazard ratios and error by quarter.

The app reads small precomputed tables (no model fitting), so it runs on a free server.

## Reproduce

```bash
pip install -r requirements.txt
python scripts/collect.py              # downloads about 55 monthly files; resumable
PYTHONPATH=src python -m rttsurv.run   # life tables, models, validation, next-quarter forecast (about 5 minutes)
PYTHONPATH=src python -m rttsurv.app_data   # dashboard tables
streamlit run app/streamlit_app.py
pytest -q
```

## Layout

```
scripts/collect.py   download and build data/processed/rtt_panel.parquet
src/rttsurv/         collect (find and download files), parse (extract -> provider x specialty x part x week band),
                     lifetable (exposure, hazards, survival, competing risks), features (modelling table),
                     models (life tables, PH GLM, spline GLM, LightGBM), run (part 2 pipeline)
                     app_data (dashboard tables)
app/                 Streamlit dashboard and its precomputed data
notebooks/           01 life tables and competing risks, 02 hazard models and forecast
reports/             result tables
tests/               unit tests
docs/                executive summary, model card, data card
```

## Licence

Code: MIT. Data: contains public sector information licensed under the Open Government Licence v3.0.
