# LendingClub: a true out-of-time credit-risk backtest

Companion to the Home Credit project. That dataset has no application dates, so a time-based split was impossible. **LendingClub has real issue dates**, so here the model is trained on the past and tested on the future the way a bank validates it. 2.26M loans loaded into PostgreSQL; 612,055 resolved 36-month loans modelled.

![performance](artifacts/figures/oot_performance.png)

## Setup (no leakage by construction)
| | |
|---|---|
| Cohort | 36-month loans issued 2010-2015, status Fully Paid (0) or Charged Off/Default (1). Chosen so every loan has *matured* before the data ends (2018Q4); including recent or longer loans would label only the fast defaults. |
| Train | 2010-01 → 2014-06 (238,414 loans, 12.6% bad) |
| Validation | 2014-07 → 2014-12 (90,615, 14.1%): early stopping, hyper-parameters, recalibration |
| **Test** | **2015, 283,026 loans, 14.9% bad** |
| Features | 30 origination-time fields only (FICO, DTI, income, ratios, credit-history length, utilisation, purpose, state, …). Everything post-origination (payments, recoveries, last FICO, hardship, settlement) is excluded. **LendingClub's own `grade` and `int_rate` are excluded too**: they are the output of its underwriting model, and a risk model should not simply copy it. |
| As-of SQL feature | `zip_hist_bad_rate`: historical default rate of the applicant's 3-digit ZIP, from a window-function cumulative table joined with a `LATERAL` lookup, using **only loans issued ≥37 months earlier**, i.e. outcomes already observable on the issue date. |

## Results (2015 test, n = 283,026)
| Metric | Logistic regression | LightGBM | LendingClub's own rate (benchmark) |
|---|---|---|---|
| AUC (95% bootstrap CI) | 0.6759 [0.673, 0.679] | **0.6781** [0.676, 0.681] | 0.6784 |
| KS | 0.2586 [0.254, 0.263] | 0.2584 [0.254, 0.263] | 0.2621 |
| Brier | 0.1217 | **0.1207** | — |
| ECE (calibration error) | 0.0291 | **0.0204** | — |

**Significance.** DeLong ΔAUC = +0.0022 (SE 0.0008, p = 0.004); paired bootstrap CI [+0.0007, +0.0037]. Statistically real but **practically small**, and KS is a statistical tie. On this data a gradient-boosting model buys very little over a logistic regression, because the origination features are weakly predictive. Without grade/rate, both models land at the AUC of LendingClub's own pricing (0.678).

**Lift (LightGBM).** Riskiest decile defaults at 30.7% (2.1× the average) and captures 21% of all defaults; the top 4 deciles capture 62%. Safest decile: 3.5%.

## What the time-based split reveals
| Finding | Number |
|---|---|
| Optimism of a random split | Same LightGBM, random 70/30 split of the same loans: **AUC 0.687** vs **0.678** out-of-time. |
| Calibration drift | Defaults rose from 10.0% (2010) to 14.9% (2015). Mean predicted PD **12.8%** vs observed **14.9%** (under-predicts in all four 2015 quarters). |
| Fixing it | Platt recalibration fitted on the validation period only: ECE 0.0204 → **0.0101**, Brier 0.1207 → 0.1204, AUC unchanged. It narrows but doesn't close the gap, because drift continues. |
| Stability | AUC by 2015 quarter: 0.675 / 0.678 / 0.683 / 0.677, stable. Input PSI: all <0.07 (FICO 0.02, DTI 0.06); score PSI 0.001. The drift is in *outcomes* (the credit cycle), not inputs. |
| Label lag | A lender in Jan 2015 would only *know* outcomes for loans issued ≤ Dec 2011. Training on only those 22,567 loans gives AUC **0.636** (LightGBM) / 0.639 (logistic). The main result is therefore slightly generous: its training labels include loans whose outcome wasn't yet visible at the test start. |

## Business translation: realised return, not a loss assumption
LendingClub reports payments, so profit is observed: return = (Σ total payments − Σ funded) ÷ Σ funded, over the approved loans. Approving everyone returns **6.55%**. Approve the lowest-risk X% by model score:

| Approval rate | Logistic | LightGBM | LightGBM − logistic (95% CI) | LightGBM profit |
|---|---|---|---|---|
| 50% | 7.53% | 7.80% | +0.27 pp [+0.21, +0.35] | $153.3M |
| 60% | 7.46% | 7.67% | +0.21 pp [+0.15, +0.27] | $177.2M |
| **70%** | **7.31%** | **7.51%** | **+0.20 pp [+0.14, +0.26]** | **$199.0M** (vs $195.0M) |
| 80% | 7.15% | 7.33% | +0.18 pp [+0.13, +0.22] | $218.4M |
| 90% | 6.89% | 7.01% | +0.11 pp [+0.07, +0.15] | $231.5M |

At 70% approval, risk-based selection lifts the return on funded dollars from 6.55% (approve all) to **7.51%**, and LightGBM adds ~$4M over logistic regression on the 2015 book. Total profit rises with approval rate because each extra loan is still profitable on average; the model improves the *return per dollar*, so the right cutoff depends on the cost of capital. Profit ignores servicing/collection costs and treats payments as undiscounted.

## Pipeline
`.csv.gz` ─(`src/load_data.py`, chunked COPY, 35 of 151 columns)→ `raw.loans` ─(`sql/features.sql`)→ `feat.model_table` ─(`src/train_eval.py`)→ `artifacts/results.json` + figure. Reproduce with `./run_all.sh`.

## Limitations
1. The gradient-boosting gain is small (ΔAUC 0.002). I would not claim it justifies the complexity on this feature set; the honest conclusion is that origination data alone caps AUC near 0.68 here.
2. Predictions under-estimate 2015 defaults by ~2 pp; a production model needs monitoring plus periodic recalibration, as shown.
3. State is LightGBM's top feature by gain (13.5%), and geography can proxy protected classes. A fair-lending review would be needed before use. This repo doesn't include a fairness audit (see the Home Credit project for that).
4. Only accepted loans have outcomes; rejected applicants are not modelled (reject-inference bias).
5. Survivorship by cohort: restricting to resolved 36-month loans excludes 60-month loans.
