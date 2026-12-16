# How long will I wait? Survival analysis of the NHS England waiting list

*Executive summary. [Live dashboard](https://nhs-waiting-list-survival.streamlit.app/). Details in the
[data card](data_card.md), [model card](model_card.md) and the two notebooks.*

## The question

About 7.1 million treatment pathways are open on the NHS England waiting list. The headline statistic, the share of
them waiting under 18 weeks, describes people **still waiting**. Patients, GPs and planners ask a different question:
**once referred, how long until treatment, and how likely is it within 18 weeks, at this hospital, in this
specialty?** That is a time-to-event question. Can it be answered, and forecast, from public data?

## How it was tested

* **Data:** every monthly Referral to Treatment extract from April 2022 to October 2026 (NHS England): for each of
  610 providers and 23 specialty groups, completed pathways by how long they had waited (the **events**) and open
  pathways by how long they have waited so far (**right-censored**), in one-week bands up to 104+ weeks.
  The totals reproduce the published list size (6.5 million in April 2022, 7.6 million at the April 2024 peak,
  7.1 million in October 2026).
* **Survival estimation:** person-weeks at risk at each wait come from the average of start- and end-of-month stocks;
  completions divided by person-weeks give a hazard per week (the piecewise-exponential estimator for grouped data).
  Admitted and non-admitted completions are treated as **competing risks**.
* **Models**, each predicting a hazard for a provider x specialty x wait interval x quarter: the England specialty
  life table, the trust's own life table (shrunk towards England), a **proportional hazards** Poisson GLM (the same
  likelihood as a Cox model with a piecewise baseline), a spline GLM (GAM-style) and **LightGBM** with a Poisson
  objective and log-exposure offset.
* **Validation through time:** fitted on data to October 2025, scored once on November 2025 to October 2026.

## The answer

| Model (scored on Nov 2025 - Oct 2026) | Poisson deviance | Error in 18-week chance |
|---|---|---|
| England specialty life table | 8.93 M | 12.1 points |
| Trust life table (shrunk) | 4.29 M | 5.2 points |
| Proportional hazards GLM | 4.96 M | 5.8 points |
| Spline GLM (GAM-style) | 5.08 M | 6.0 points |
| **LightGBM** | **3.65 M** | **5.0 points** |

**Six findings:**

1. **The chance of quick treatment has not moved.** A new referral has had about a **57% chance of completion within
   18 weeks** in every year since 2022, while the list rose to 7.6 million and fell back. What improved is the tail:
   completion within 52 weeks rose from 86% to 92% as very long waits were cleared.
2. **Specialty matters most.** Neurology (40%), oral surgery (44%) and ENT (45%) are slowest within 18 weeks; elderly
   medicine (74%) and cardiothoracic surgery (68%) are among the fastest. Median waits range from about 7 to 24 weeks.
3. **Waiting for an operation is much slower than waiting to be seen.** Most quick completions are outpatient
   discharges. Only **11% of trauma and orthopaedic referrals end in an operation within 18 weeks**, and 27% within
   a year.
4. **Where you are referred makes a large difference.** Among trusts with over 1,000 people waiting in trauma and
   orthopaedics, the forecast chance of completion within 18 weeks ranges from 28% (slowest tenth) to 67% (fastest
   tenth). 57% of large trust-specialty lists are slower than England.
5. **Backlog predicts slowness, and speed persists.** Per standard deviation, a larger share of the list already past
   18 weeks lowers the weekly chance of treatment by 13%, a growing list by 11%, and referrals outpacing completions by
   10%. A trust that has been fast recently stays fast (hazard ratio 1.71).
6. **Many pathways leave without a reported completion.** About **17 per 100 completions**, 3.4 million in the last
   12 months, leave the list through validation or other removals. Survival estimates that count only reported
   completions look slower than stock-based statistics for this reason.

## How much to trust it

* **Aggregates, not patients.** Estimates describe referrals in general at a trust, not any one patient, whose wait
  depends on clinical urgency. Not medical advice.
* **Steady-state assumption:** hazards come from monthly stocks and flows, which assumes waits are roughly stable
  within a quarter.
* **Trust history is a strong baseline:** LightGBM improves the hazard fit by 15% over the trust's own life table but
  the 18-week probability only slightly (5.0 vs 5.2 points). Most of the signal is in the trust's recent past.
* **Small lists are noisy:** the dashboard shows providers with at least 50 waiting; the evaluation used cells with at
  least 2,000 person-weeks in the first 18 weeks.

## Recommendations

1. **Patients and GPs:** use the trust comparison when choosing where to be referred (patient choice); differences of
   20-40 points in the 18-week chance are common within a specialty.
2. **Integrated care boards:** move referrals towards providers with spare capacity, especially in trauma and
   orthopaedics, ENT and oral surgery, and watch the leading indicators (share over 18 weeks, list growth,
   referrals vs completions), which predict slowdowns a quarter ahead.
3. **NHS England:** publish a survival-based measure (chance of treatment within 18 weeks from referral) beside the
   stock-based one, and report validation removals explicitly.
4. **Operating the model:** refresh monthly with the new extract (`collect.py`, then `rttsurv.run`), and recheck
   calibration (predicted vs observed completions) each quarter.

*Data: NHS England Referral to Treatment waiting times, Open Government Licence v3.0.*
