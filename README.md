# Retail Investing Growth & Risk Analytics

**Personal portfolio project — Ishan Moudgil, 2026**

An end-to-end data science project on a synthetic consumer-fintech dataset: SQL
business analysis, a randomised experiment, a causal study of a self-selected
feature rollout, and a fraud risk model with a cost-based decision threshold.

Built to practise the work a growth / risk data science team actually does —
designing and reading experiments, separating correlation from causation on
observational data, and turning a model score into an operational decision.

---

## Why this project exists

Most student data science projects stop at "I trained a classifier and got 94%
accuracy." That skips the parts that matter in production: whether the estimate
is *causal*, whether the experiment was *valid*, and what threshold the business
should actually *use*.

Every analysis here is run against data with a **known ground truth**, so the
methods can be scored on whether they recover the right answer rather than on
whether the output looks plausible.

| Analysis | True effect | Recovered |
|---|---|---|
| A/B test on 30-day deposits | **+$18.00** | +$17.17 naive, **+$18.88 with CUPED** |
| A/B test on auto-deposit setup | **+2.50pp** | +2.80pp (95% CI +1.68 to +3.93) |
| Guardrail: support tickets | **no effect** | +0.004, p = 0.29 (correctly null) |
| Round-ups feature adoption | **+$25.00/mo** | +$126 naive, +$32 DiD, **+$25.54 matched DiD** |

The last row is the headline finding: **the naive number overstates the feature's
value by roughly 5x.** A budget decision built on it would be badly wrong.

---

## What's in this repo

```
fintech-growth-risk-analytics/
├── README.md
├── requirements.txt
├── src/
│   ├── generate_data.py          synthetic dataset with known ground truth
│   ├── build_database.py         load CSVs into a SQLite warehouse
│   ├── queries.sql               7 business questions
│   ├── sql_analysis.py           run + save the SQL results
│   ├── experiment_analysis.py    SRM, Welch, CUPED, Bayesian, guardrails
│   ├── causal_analysis.py        propensity matching + difference-in-differences
│   ├── risk_model.py             fraud model, PR-AUC, cost-optimal threshold
│   └── run_all.py                the whole pipeline
├── docs/
│   ├── findings-memo.md          the one-page version for a stakeholder
│   └── methodology.md            why each method was chosen
├── data/                         generated
└── outputs/                      generated: results text + charts
```

---

## The four analyses

### 1. SQL business layer (`queries.sql`)

Seven questions answered against a SQLite warehouse rather than against CSVs,
because SQL-first is how the work is actually done: acquisition quality by
channel, cohort drift over time, deposit concentration by province, an
experiment sanity check, fraud rate and exposed dollars by transaction type and
account tenure, and feature adoption by channel.

### 2. Experiment analysis (`experiment_analysis.py`)

A randomised "recurring deposit nudge" test, run the way an experimentation
platform would gate a shipping decision:

1. **Sample ratio mismatch** — chi-square on the arm split, checked first because
   a failed SRM invalidates everything after it
2. **Pre-experiment balance** — standardised mean difference on the pre-period
3. **Primary metric** — Welch t-test with a confidence interval
4. **CUPED** — variance reduction using pre-period deposits as a covariate
5. **Secondary metric** — two-proportion z-test on a binary outcome
6. **Bayesian view** — Beta-Binomial posteriors, P(better), and expected loss
7. **Guardrail** — support tickets, confirmed flat
8. **Sensitivity** — winsorised re-run, Mann-Whitney, and the MDE at 80% power

**Result that matters:** CUPED cut outcome variance by **80.8%** and the
confidence interval by **56.3%** — the same experiment, the same runtime, a
materially more precise answer, and an estimate that lands closer to the truth.

### 3. Causal inference (`causal_analysis.py`)

The "round-ups" feature shipped to everyone and clients opted in, so adopters
are systematically more engaged than non-adopters. Four estimators of the same
quantity, built up so the bias is visible instead of assumed away:

| Estimator | Estimate | Error vs truth |
|---|---:|---:|
| Naive adopters vs non-adopters | +$126.42 | **+$101.42** |
| Difference-in-differences | +$32.14 | +$7.14 |
| **Propensity-matched DiD** | **+$25.54** | **+$0.54** |
| Regression-adjusted DiD | +$25.90 | +$0.90 |

Matching drives covariate imbalance from an SMD of **+0.83 to +0.014** on
pre-period deposits. Two estimators resting on different assumptions landing
together is far more convincing than one estimate reported alone.

### 4. Fraud risk model (`risk_model.py`)

Rare-event classification at **0.7% prevalence**, evaluated honestly:

- **Chronological** train/test split — a random split lets the model learn from
  the future
- Regularised logistic baseline vs gradient-boosted trees
- Selected on **PR-AUC**, not ROC-AUC, because ROC flatters imbalanced
  classifiers with a huge true-negative mass
- No class weighting or resampling, which would wreck calibration for nothing

| Metric | Value |
|---|---|
| PR-AUC | **0.134** (19x the prevalence baseline) |
| ROC-AUC | 0.872 |
| Brier score | 0.0064 |
| Recall at cost-optimal threshold | **55.7%** |
| Expected fraud cost avoided | **63%** |
| Precision reviewing the top 1% | 17.8% vs 0.69% at random (**26x**) |

The default 0.5 cutoff flags **9 transactions out of 67,611** and is effectively
useless. Sweeping the threshold against a cost model — missed fraud costs the
transaction amount, a false alarm costs $8 of review and client friction —
lands at 0.024 and avoids **$139,163** of the **$220,689** exposed.

Permutation importance ranks new payee, country mismatch, amount z-score
against the client's own history, and 24-hour velocity at the top, which matches
how the fraud was generated — the sanity check that the model learned signal
rather than noise.

---

## Running it

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/run_all.py
```

The full pipeline runs in about **5 seconds** and writes results and charts to
`outputs/`. Every script is seeded, so the numbers above reproduce exactly.

Individual steps:

```bash
python src/generate_data.py        # 60k clients, 200k transactions
python src/build_database.py       # SQLite warehouse
python src/sql_analysis.py         # 7 business questions
python src/experiment_analysis.py  # A/B test
python src/causal_analysis.py      # matched DiD
python src/risk_model.py           # fraud model
```

---

## Honest scope disclosure

- **All data is synthetic.** It is generated by `src/generate_data.py` with
  effects I chose. No real client, transaction, or company data is used
  anywhere in this repo.
- Synthetic data means the modelling assumptions are closer to satisfied than
  they would ever be in production. Real data brings drift, missingness,
  logging bugs, and label delay, none of which this project simulates.
- The residual bias in the matched estimate (+$0.54) is real and expected:
  matching on a noisy proxy for a latent confounder cannot fully close the gap.
  That limitation is stated rather than hidden.
- The cost model for fraud is illustrative. Real thresholds get set with the
  risk team's actual loss data and review capacity.

---

## What I would do next

- **Sequential testing** with always-valid confidence sequences, so experiments
  can be monitored without inflating the false-positive rate from peeking
- **Heterogeneous treatment effects** on the nudge, to find who it works for
  rather than reporting a single average
- **Fairness review** of the fraud model across province and age band before it
  could ever gate a real payment
- **Drift monitoring** on the score distribution, with a feedback loop so
  confirmed fraud cases retrain the model
