# Methodology notes

Why each method was chosen, and what it would take to break it. Written so the
choices can be defended in conversation rather than just cited.

---

## Experimentation

### Sample ratio mismatch runs first

If the arms are not split the way randomisation intended, something is wrong
with assignment, exposure logging, or the analysis population — and every
number after that is suspect. A chi-square against the expected split catches
this in one line. It is tested before anything else because a significant SRM
means the correct action is to stop and debug, not to interpret the result.

### Welch rather than Student's t-test

Welch does not assume equal variances across arms. Treatment can change the
spread of a metric, not just its centre, and Welch costs essentially nothing in
power when variances happen to be equal. There is no good reason to use the
equal-variance version by default.

### CUPED

$$Y_{adj} = Y - \theta (X - \bar{X}), \qquad \theta = \frac{\mathrm{Cov}(Y, X)}{\mathrm{Var}(X)}$$

The covariate $X$ is the client's **pre-period** deposits. Because it is
measured before treatment, it cannot absorb any part of the effect, so the
adjustment is unbiased. What it removes is between-client variance that was
always going to be there — some clients simply deposit more than others, and
that has nothing to do with the nudge.

Variance reduction scales with $\rho^2$. Here $\rho = 0.90$, giving an **80.8%**
reduction and a **56.3%** tighter interval. The practical consequence is that
the same experiment either reads out sooner or detects a smaller effect.

CUPED fails when there is no meaningful pre-period — new users, or a metric
that did not exist before launch. In those cases a pre-period covariate from a
correlated metric can still help, but the gain is smaller.

### Bayesian posteriors alongside the p-value

A p-value answers "would this data be surprising if there were no effect?"
A product manager usually wants "how likely is this to be better, and what does
it cost me if I ship and I am wrong?" Beta-Binomial posteriors on a binary
metric answer the second question directly through **expected loss**, which is
the average regret of shipping across the posterior.

Both are reported because they answer different questions, not because one
supersedes the other.

### Guardrails and sensitivity

A guardrail metric with genuinely no effect is included deliberately: an
analysis that finds significance everywhere is a broken analysis. Support
tickets came back at p = 0.29, which is the correct answer.

Money metrics are heavy-tailed, so the primary result is re-run winsorised at
the 99th percentile and cross-checked with Mann-Whitney. If a result only
survives with the tail included, it is being driven by a handful of clients and
should be described that way.

### Minimum detectable effect

$$\mathrm{MDE} = (z_{1-\alpha/2} + z_{1-\beta}) \sqrt{\frac{2\sigma^2}{n}}$$

Reported after the fact to answer "was this test capable of detecting an effect
this size?" A non-significant result from an underpowered test is not evidence
of no effect, and the MDE is what distinguishes the two.

---

## Causal inference on observational data

### The problem

Round-ups shipped to everyone and clients opted in. Adopters are more engaged,
and engagement drives deposits directly. The naive gap therefore measures
**selection plus effect**, and here selection is roughly four fifths of it.

### Why difference-in-differences is not enough

DiD removes anything **fixed** about a client. It assumes **parallel trends** —
that both groups would have moved the same way absent the feature. In this data
that assumption is deliberately false: higher-value clients grow faster in the
post period regardless of adoption. DiD lands at +$32.14 against a truth of
+$25.00, so the residual bias is real and in the direction you would predict.

### Propensity-score matched DiD

A logistic model estimates $P(\text{adopt} \mid X)$ from **pre-treatment**
observables only — tenure, prior sessions, prior deposits, channel, age band,
province. Adopters are then matched 1:1 without replacement to the nearest
non-adopter on the **logit** of the propensity score, within a caliper of 0.2
standard deviations, after trimming to the region of common support.

Three deliberate choices:

- **Logit rather than raw propensity** — closer to normally distributed, so a
  fixed caliper behaves consistently across the range instead of being far too
  strict near 0 and 1.
- **Caliper** — refusing a bad match is better than accepting one. About 56% of
  adopters matched, which means the estimate is an ATT on the matched
  subpopulation, and that is stated rather than glossed over.
- **Shuffling treated units before greedy matching** — otherwise match quality
  depends on row order.

Balance is checked with standardised mean differences before and after.
Pre-period deposits go from **+0.83 to +0.014**, comfortably inside the
conventional |SMD| < 0.1 bar. Balance on observables is the only thing matching
can deliver — it says nothing about unobserved confounders.

### Regression-adjusted DiD as a cross-check

$$\Delta y_i = \beta_0 + \tau \, \text{adopted}_i + X_i' \beta + \varepsilon_i$$

Fitting the **change** rather than the level differences out anything fixed
about the client; the covariates then absorb the differential trend. It rests
on a functional-form assumption that matching does not, which is exactly why
it is worth running: two estimators with different failure modes agreeing to
within $0.36 is much stronger evidence than either alone.

### The residual bias is stated, not hidden

The matched estimate is +$25.54 against a truth of +$25.00. The remaining
$0.54 is expected — matching uses observed pre-period deposits, which are a
*noisy* proxy for the latent engagement that actually drives both adoption and
growth. Conditioning on a noisy proxy cannot fully close the gap. Reporting
this rather than claiming exact recovery is the honest version.

---

## Rare-event modelling

### Chronological split

Fraud patterns drift, and attackers adapt. A random split lets the model learn
from transactions that happen after the ones it is tested on, which inflates
every metric and never reproduces in production. Train is everything before
May 1; test is everything after.

### PR-AUC over ROC-AUC

At 0.7% prevalence, ROC-AUC is dominated by the enormous true-negative mass and
looks respectable for a model with poor precision. Precision-recall only
involves quantities the risk team cares about — of the transactions we flag,
how many are actually fraud, and of the fraud out there, how much do we catch.
PR-AUC is reported against the prevalence baseline, since 0.134 is meaningless
without knowing that random guessing scores 0.007.

### No class weighting or resampling

Both are common reflexes on imbalanced data and both are wrong here. They do
not improve ranking, and they systematically distort predicted probabilities —
which matters because the threshold is chosen from a **cost model** that needs
calibrated scores. Removing `class_weight="balanced"` improved the Brier score
by more than an order of magnitude with no loss in PR-AUC.

### Cost-optimal threshold

$$\text{cost}(t) = \sum_{\text{missed fraud}} \text{amount}_i + c_{FP} \cdot |\text{false positives}(t)|$$

A missed fraud costs the transaction amount; a false alarm costs about $8 in
review time and client friction. Sweeping $t$ and minimising gives 0.024, which
recovers 55.7% of fraud and avoids 63% of expected loss.

The default 0.5 threshold flags 9 of 67,611 transactions. It is not a
conservative choice — it is the wrong tool, and it is the single most common
mistake in imbalanced classification.

### Review budget framing

If capacity rather than cost is the binding constraint, the relevant question
is "what does the top 1% of scores buy us?" — 25.6% recall at 17.8% precision,
26x better than random. Framing the model against capacity is usually more
actionable for an operations team than a threshold in probability units.

### Calibration and explainability

Calibration is plotted by score decile because a score used in a cost
calculation has to mean what it says. Permutation importance is measured as the
drop in PR-AUC when a feature is shuffled, evaluated on held-out data, and the
ranking is checked against how the fraud was generated — a model that ranks
noise features highly has learned something other than fraud.

---

## Known limitations

- **Synthetic data.** Real data brings drift, missingness, logging bugs, and
  delayed labels. None of that is simulated here.
- **Fraud labels are assumed complete.** In production, fraud is discovered
  late and unreported cases are silently labelled negative.
- **Matching handles observed confounders only.** No design can rule out an
  unobserved one; a randomised holdback at launch can.
- **The cost model is illustrative.** Real thresholds get set with the risk
  team's own loss data and review capacity.
