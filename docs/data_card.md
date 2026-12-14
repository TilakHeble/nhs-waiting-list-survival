# Data card: NHS England RTT waiting times panel

**Source:** NHS England, Consultant-led Referral to Treatment (RTT) Waiting Times, monthly full CSV extracts.
**Licence:** Open Government Licence v3.0.
**Coverage:** April 2022 to the latest published month; NHS and independent-sector providers in England.

## Unit

One row per month x provider x treatment function x RTT part, with commissioners summed out.
Columns `w000` ... `w103` count pathways that had waited more than *k* and up to *k*+1 weeks; `w104p` counts more than
104 weeks. `total` is the sum over bands; `unknown_start` counts pathways with no recorded clock start (excluded from
the bands).

## Known limitations

* **Aggregate counts, not patients.** Each month gives the distribution of waits for pathways that ended that month
  and for those still open at month end. Survival estimates are built from these cross-sections (a pseudo-cohort life
  table), which assumes waits are roughly stable within the window used.
* **Validation removals.** Some pathways close because the patient no longer needs treatment, not because they were
  treated; they appear as non-admitted completions.
* **Treatment function codes** changed in 2021 (more specialties shown separately); `C_999` is the all-specialty total
  and must not be added to the others.
* **Revisions:** a month is occasionally republished; the collector keeps the latest file.
