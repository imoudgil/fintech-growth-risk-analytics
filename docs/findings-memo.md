# Growth & Risk Findings

**To:** Product, Growth, and Risk
**From:** Data Science
**Re:** Deposit nudge experiment, round-ups impact, and fraud scoring
**Data:** Synthetic platform dataset — 60,000 clients, 200,000 transactions

---

## The three decisions

| Question | Recommendation | Confidence |
|---|---|---|
| Ship the recurring-deposit nudge? | **Ship**, with a holdback | High |
| How much value do round-ups create? | **~$25/month per adopter**, not the $126 the dashboard shows | High |
| Deploy the fraud model? | **Yes, as a review queue** — not an auto-block | Medium-high |

---

## 1. The deposit nudge works, and it is cheap

The nudge lifted 30-day deposits by **$18.88 per client** (95% CI $16.67 to
$21.09) and auto-deposit setup by **2.80 percentage points** (95% CI 1.68 to
3.93). Support tickets did not move (p = 0.29), so the lift did not come at the
cost of service load.

Two things are worth flagging about *how* we got that number.

First, the experiment passed its validity checks before we read the result:
the arm split was clean (p = 0.47 on sample ratio mismatch) and the pre-period
deposits were balanced (SMD = -0.009). Those checks come first because a
broken randomisation makes every downstream number meaningless.

Second, applying **CUPED** — adjusting each client's outcome by their own
pre-period deposits — cut outcome variance by **80.8%** and tightened the
confidence interval by **56.3%**. That is the same experiment and the same
runtime producing a materially more precise estimate. Adopting CUPED as the
default for money metrics would let future tests either read out faster or
detect smaller effects at the same duration.

**Caveat before we celebrate:** a nudge can pull deposits *forward* rather than
create new ones. The 30-day window cannot distinguish those. Recommend a small
long-term holdback to measure whether the lift persists at 90 days.

---

## 2. Round-ups are worth about a fifth of what the dashboard says

The current adopter-vs-non-adopter comparison shows round-ups users depositing
**$126/month more** than non-users. That number is not the effect of the
feature. It is mostly selection: adopters were already depositing **$94/month
more before round-ups existed**.

Correcting for this in stages:

| Method | Estimate | What it fixes |
|---|---:|---|
| Naive comparison | +$126.42 | nothing |
| Difference-in-differences | +$32.14 | fixed differences between clients |
| **Propensity-matched DiD** | **+$25.54** | also the faster growth of high-value clients |
| Regression-adjusted DiD | +$25.90 | same, parametrically |

Matching reduced imbalance on pre-period deposits from an SMD of **+0.83 to
+0.014**, and the two corrected estimators agree to within $0.36 despite
resting on different assumptions.

**Why this matters commercially:** at +$126 the feature looks like it justifies
significant further investment. At +$25 it is a solid but modest win, and the
engineering roadmap should be prioritised accordingly. Any team reporting the
naive number is overstating their impact by roughly **5x**.

**Recommendation:** stop reporting the raw adoption gap in the growth dashboard.
Replace it with the matched estimate, and where a feature is important enough to
justify it, hold out a randomised slice at launch so we never have to do this
correction after the fact.

---

## 3. The fraud model should feed a queue, not block payments

At **0.7% prevalence**, a gradient-boosted model reaches **PR-AUC 0.134** —
about **19x** the random baseline — with ROC-AUC 0.872 and a Brier score of
0.0064. It was trained on transactions before May 1 and tested on transactions
after, because a random split would let the model learn from the future.

The operational finding is about the threshold, not the model:

| Policy | Expected cost | Transactions flagged |
|---|---:|---:|
| No model | $220,689 | 0 |
| Default 0.5 cutoff | $219,093 | 9 |
| **Cost-optimal 0.024** | **$81,526** | 3,554 |

The default 0.5 threshold flags **9 transactions out of 67,611** and saves
almost nothing, while still reporting over 99% accuracy. Choosing the threshold
against an explicit cost model — a missed fraud costs the transaction amount, a
false alarm costs about $8 in review time and client friction — recovers
**55.7% of fraud** and avoids **$139,163**, or **63%** of exposed losses.

If review capacity is the binding constraint instead, reviewing the **top 1%**
of scored transactions catches **25.6%** of fraud at **17.8% precision**, which
is **26x** better than reviewing at random.

The model's top signals are new payee, country mismatch, transaction size
relative to the client's own history, and 24-hour velocity — all explainable to
a human reviewer, which matters when someone has to justify a hold to a client.

**Before production:** a fairness review across province and age band, score
drift monitoring, and a feedback loop so confirmed cases retrain the model.

---

## What I would want next

1. A **holdback** on the deposit nudge to test durability past 30 days.
2. **Randomised rollout slices** for future features, so causal correction is
   not needed retrospectively.
3. **Sequential testing** so experiments can be monitored safely without the
   false-positive inflation that comes from peeking.
4. **Heterogeneous effects** on the nudge — a $19 average may hide a large
   effect on one segment and nothing on another.

---

*All figures come from synthetic data generated by `src/generate_data.py`. The
true effects were known in advance, which is what allows each method to be
scored on accuracy rather than plausibility.*
