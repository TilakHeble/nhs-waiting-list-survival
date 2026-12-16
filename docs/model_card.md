# Model card: NHS waiting list hazard models

## Purpose

Estimate and forecast, for each NHS England provider and specialty, the weekly hazard of a referral being completed
(treated, or seen and discharged) at each length of wait, and from it the chance of completion within 18 and 52
weeks and the median wait. For planning, referral choice and research; not for decisions about individual patients.

## Data

NHS England RTT monthly extracts, April 2022 to October 2026 (see the [data card](data_card.md)). Unit: 3-month block
x provider x specialty x wait interval (19 intervals, 0-1 ... 78-104 and 104+ weeks); 953,000 rows. Events: completed
pathways (admitted + non-admitted) in the interval; exposure: person-weeks, from the average of start- and end-of-month
open pathways times weeks in the month.

## Models

| Code | Model | Details |
|---|---|---|
| A | England specialty life table | hazard per specialty x interval over the previous 4 blocks |
| B | Trust life table | own hazard over the previous 4 blocks, shrunk to A with 200 person-weeks of prior weight |
| C | Proportional hazards GLM | Poisson rate model weighted by exposure; baseline per specialty x interval; region, quarter; 9 lagged covariates (L2 penalty 1e-4) |
| D | Spline GLM | as C with cubic splines (5 knots) for the covariates |
| E | LightGBM | Poisson objective, init score log(exposure); 63 leaves, learning rate 0.05, 710 trees chosen by early stopping on May-Oct 2025 |

Covariates (from the previous block): log list size, list growth, share over 18 and over 52 weeks, share awaiting
admission, admitted share of completions, referrals relative to completions, whole-trust list growth, the trust's
recent hazard relative to England.

## Evaluation

Trained on blocks to October 2025; scored once on November 2025 to October 2026 (4 blocks, 214,000 rows).

| Model | Poisson deviance | vs A | 18-week error (points) | within 5 points | predicted / observed |
|---|---|---|---|---|---|
| A | 8.93 M | | 12.1 | 27% | 0.98 |
| B | 4.29 M | -52% | 5.2 | 62% | 0.99 |
| C | 4.96 M | -44% | 5.8 | 55% | 0.95 |
| D | 5.08 M | -43% | 6.0 | 53% | 0.96 |
| **E** | **3.65 M** | **-59%** | **5.0** | **62%** | **1.02** |

18-week error compares predicted and observed chance of completion within 18 weeks for provider-specialty-quarter cells
with at least 2,000 person-weeks in the first 18 weeks, weighted by exposure. LightGBM is best in all four test
quarters.

## Limitations

* Aggregate, steady-state estimates; individual waits depend on clinical priority.
* Only reported completions count as events; about 17 per 100 completions leave the list otherwise.
* The 104+ week interval is open; curves beyond 104 weeks are not estimated.
* Provider and specialty coding changes, mergers and independent-sector growth can shift hazards; retrain monthly.
* The spline GLM did not beat the linear GLM at this penalty; it is reported for completeness.
