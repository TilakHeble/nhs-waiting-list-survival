# How long will I wait? Survival analysis of the NHS England waiting list

[![tests](https://github.com/TilakHeble/nhs-waiting-list-survival/actions/workflows/tests.yml/badge.svg)](https://github.com/TilakHeble/nhs-waiting-list-survival/actions/workflows/tests.yml)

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

> **Status: in progress.** Part 1 (data collection and the monthly panel) is here.
> Part 2 (survival models) and part 3 (dashboard and write-up) follow.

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

## Reproduce

```bash
pip install -r requirements.txt
python scripts/collect.py        # downloads about 55 monthly files; resumable
pytest -q
```

## Layout

```
scripts/collect.py   download and build data/processed/rtt_panel.parquet
src/rttsurv/         collect (find and download files), parse (extract -> provider x specialty x part x week band)
tests/               unit tests with a small sample extract
docs/                data card
```

## Licence

Code: MIT. Data: contains public sector information licensed under the Open Government Licence v3.0.
