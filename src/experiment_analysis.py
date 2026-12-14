"""
Analysis of the randomised 'recurring deposit nudge' experiment.

The point of this script is not just to produce a p-value. It walks the same
checks an experimentation team runs before a result is allowed to influence a
shipping decision:

  1. Sample ratio mismatch (SRM)  -- did randomisation actually work?
  2. Pre-experiment balance       -- are the arms comparable before treatment?
  3. Primary metric               -- Welch t-test + confidence interval
  4. CUPED                        -- variance reduction using the pre-period
  5. Secondary metric             -- two-proportion test on a binary outcome
  6. Bayesian view                -- P(treatment better) and expected loss
  7. Guardrail                    -- confirm nothing got worse
  8. Sensitivity                  -- MDE, and a winsorised re-run of a
                                     heavy-tailed metric

Ground truth built into the data: +$18.00 on 30-day deposits, +2.5pp on
auto-deposit setup, and no effect on support tickets.

Run:  python src/experiment_analysis.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
OUT_DIR = BASE_DIR / "outputs"

ALPHA = 0.05
SEED = 11

TRUE_DEPOSIT_ATE = 18.00
TRUE_AUTODEPOSIT_LIFT = 0.025

report: list[str] = []


def log(line: str = "") -> None:
    print(line)
    report.append(line)


def section(title: str) -> None:
    log()
    log(title)
    log("-" * len(title))


def srm_check(frame: pd.DataFrame) -> None:
    """A failed SRM invalidates everything downstream, so it runs first."""
    counts = frame["variant"].value_counts().sort_index()
    expected = np.full(len(counts), counts.sum() / len(counts))
    chi2, p_value = stats.chisquare(counts.to_numpy(), expected)

    section("1. Sample ratio mismatch check")
    for variant, n in counts.items():
        log(f"  {variant:<10} {n:>7,}  ({n / counts.sum():.3%})")
    log(f"  chi-square = {chi2:.3f}, p = {p_value:.3f}")
    log(
        "  PASS - split is consistent with 50/50."
        if p_value > 0.01
        else "  FAIL - investigate assignment or logging before reading results."
    )


def balance_check(control: pd.DataFrame, treatment: pd.DataFrame) -> None:
    """Pre-period covariates should be indistinguishable across arms."""
    section("2. Pre-experiment balance")
    pre_c = control["deposits_prior_30d"]
    pre_t = treatment["deposits_prior_30d"]
    t_stat, p_value = stats.ttest_ind(pre_t, pre_c, equal_var=False)
    pooled_sd = np.sqrt((pre_c.var(ddof=1) + pre_t.var(ddof=1)) / 2)
    smd = (pre_t.mean() - pre_c.mean()) / pooled_sd

    log(f"  pre-period deposits  control ${pre_c.mean():,.2f} | "
        f"treatment ${pre_t.mean():,.2f}")
    log(f"  standardised mean difference = {smd:+.4f} (|SMD| < 0.1 is balanced)")
    log(f"  Welch t = {t_stat:+.3f}, p = {p_value:.3f}")


def welch_test(treat: np.ndarray, ctrl: np.ndarray) -> dict:
    """Welch t-test with a difference-in-means confidence interval."""
    diff = treat.mean() - ctrl.mean()
    se = np.sqrt(treat.var(ddof=1) / treat.size + ctrl.var(ddof=1) / ctrl.size)
    dof = se**4 / (
        (treat.var(ddof=1) / treat.size) ** 2 / (treat.size - 1)
        + (ctrl.var(ddof=1) / ctrl.size) ** 2 / (ctrl.size - 1)
    )
    t_stat = diff / se
    p_value = 2 * stats.t.sf(abs(t_stat), dof)
    margin = stats.t.ppf(1 - ALPHA / 2, dof) * se
    return {
        "diff": diff,
        "se": se,
        "t": t_stat,
        "p": p_value,
        "ci_low": diff - margin,
        "ci_high": diff + margin,
    }


def primary_metric(control: pd.DataFrame, treatment: pd.DataFrame) -> dict:
    section("3. Primary metric - 30-day deposits")
    ctrl = control["deposits_30d"].to_numpy()
    treat = treatment["deposits_30d"].to_numpy()
    result = welch_test(treat, ctrl)

    log(f"  control    mean ${ctrl.mean():,.2f}  (sd ${ctrl.std(ddof=1):,.2f}, "
        f"n {ctrl.size:,})")
    log(f"  treatment  mean ${treat.mean():,.2f}  (sd ${treat.std(ddof=1):,.2f}, "
        f"n {treat.size:,})")
    log(f"  lift       ${result['diff']:+,.2f}  "
        f"({result['diff'] / ctrl.mean():+.2%} relative)")
    log(f"  95% CI     [${result['ci_low']:+,.2f}, ${result['ci_high']:+,.2f}]")
    log(f"  Welch t = {result['t']:+.3f}, p = {result['p']:.5f}")
    log(f"  decision   {'SIGNIFICANT' if result['p'] < ALPHA else 'not significant'} "
        f"at alpha = {ALPHA}")
    log(f"  ground truth was ${TRUE_DEPOSIT_ATE:,.2f} - "
        f"{'inside' if result['ci_low'] <= TRUE_DEPOSIT_ATE <= result['ci_high'] else 'OUTSIDE'} "
        "the interval")
    return result


def cuped(control: pd.DataFrame, treatment: pd.DataFrame, naive: dict) -> dict:
    """Controlled-experiment Using Pre-Experiment Data.

    Y_adj = Y - theta * (X - E[X]) with theta = Cov(Y, X) / Var(X). The
    adjustment is unbiased because X is measured before treatment, so it
    cannot absorb any of the effect -- it only strips out pre-existing
    between-client variance.
    """
    section("4. CUPED variance reduction")
    combined = pd.concat([control, treatment], ignore_index=True)
    y = combined["deposits_30d"].to_numpy()
    x = combined["deposits_prior_30d"].to_numpy()

    theta = np.cov(y, x, ddof=1)[0, 1] / np.var(x, ddof=1)
    x_mean = x.mean()
    combined["deposits_cuped"] = y - theta * (x - x_mean)

    adj_ctrl = combined.loc[combined["variant"] == "control", "deposits_cuped"].to_numpy()
    adj_treat = combined.loc[combined["variant"] == "treatment", "deposits_cuped"].to_numpy()
    result = welch_test(adj_treat, adj_ctrl)

    var_before = np.var(y, ddof=1)
    var_after = np.var(combined["deposits_cuped"], ddof=1)
    correlation = np.corrcoef(y, x)[0, 1]

    log(f"  corr(post, pre) = {correlation:.3f}, theta = {theta:.4f}")
    log(f"  variance {var_before:,.0f} -> {var_after:,.0f} "
        f"({1 - var_after / var_before:.1%} reduction)")
    log(f"  adjusted lift ${result['diff']:+,.2f}  "
        f"95% CI [${result['ci_low']:+,.2f}, ${result['ci_high']:+,.2f}]")
    log(f"  Welch t = {result['t']:+.3f}, p = {result['p']:.5f}")
    log(f"  CI width {naive['ci_high'] - naive['ci_low']:,.2f} -> "
        f"{result['ci_high'] - result['ci_low']:,.2f} "
        f"({1 - (result['ci_high'] - result['ci_low']) / (naive['ci_high'] - naive['ci_low']):.1%} tighter)")
    log("  Same experiment, same runtime, a materially more precise estimate.")
    return result | {"series": combined}


def secondary_metric(control: pd.DataFrame, treatment: pd.DataFrame) -> dict:
    section("5. Secondary metric - auto-deposit setup rate")
    c_success, c_n = int(control["autodeposit_setup"].sum()), len(control)
    t_success, t_n = int(treatment["autodeposit_setup"].sum()), len(treatment)
    p_c, p_t = c_success / c_n, t_success / t_n

    pooled = (c_success + t_success) / (c_n + t_n)
    se_pooled = np.sqrt(pooled * (1 - pooled) * (1 / c_n + 1 / t_n))
    z = (p_t - p_c) / se_pooled
    p_value = 2 * stats.norm.sf(abs(z))

    se_unpooled = np.sqrt(p_c * (1 - p_c) / c_n + p_t * (1 - p_t) / t_n)
    margin = stats.norm.ppf(1 - ALPHA / 2) * se_unpooled

    log(f"  control    {p_c:.3%}  ({c_success:,}/{c_n:,})")
    log(f"  treatment  {p_t:.3%}  ({t_success:,}/{t_n:,})")
    log(f"  lift       {(p_t - p_c) * 100:+.2f}pp  "
        f"95% CI [{(p_t - p_c - margin) * 100:+.2f}pp, {(p_t - p_c + margin) * 100:+.2f}pp]")
    log(f"  z = {z:+.3f}, p = {p_value:.5f}")
    log(f"  ground truth was {TRUE_AUTODEPOSIT_LIFT * 100:+.2f}pp")
    return {
        "c_success": c_success, "c_n": c_n,
        "t_success": t_success, "t_n": t_n,
        "diff": p_t - p_c, "p": p_value,
    }


def bayesian_view(binary: dict, rng: np.random.Generator) -> dict:
    """Beta-Binomial posteriors give a decision-ready answer.

    A p-value says 'the data would be surprising under no effect'. A product
    manager usually wants 'how likely is this to be better, and what does it
    cost me if I am wrong'. Expected loss answers the second question.
    """
    section("6. Bayesian view of the secondary metric")
    draws = 200_000
    post_c = rng.beta(1 + binary["c_success"],
                      1 + binary["c_n"] - binary["c_success"], draws)
    post_t = rng.beta(1 + binary["t_success"],
                      1 + binary["t_n"] - binary["t_success"], draws)

    prob_better = float((post_t > post_c).mean())
    uplift = post_t - post_c
    expected_loss_ship = float(np.maximum(post_c - post_t, 0).mean())
    lo, hi = np.percentile(uplift, [2.5, 97.5])

    log(f"  P(treatment > control) = {prob_better:.3%}")
    log(f"  posterior mean uplift  = {uplift.mean() * 100:+.2f}pp")
    log(f"  95% credible interval  = [{lo * 100:+.2f}pp, {hi * 100:+.2f}pp]")
    log(f"  expected loss if we ship = {expected_loss_ship * 100:.4f}pp")
    log("  Ship threshold used here: P(better) > 95% and expected loss < 0.05pp.")
    log(f"  verdict: {'SHIP' if prob_better > 0.95 and expected_loss_ship < 0.0005 else 'HOLD'}")
    return {"post_c": post_c, "post_t": post_t, "prob_better": prob_better}


def guardrail(control: pd.DataFrame, treatment: pd.DataFrame) -> None:
    section("7. Guardrail - support tickets per client")
    ctrl = control["support_tickets_30d"].to_numpy()
    treat = treatment["support_tickets_30d"].to_numpy()
    result = welch_test(treat, ctrl)

    log(f"  control {ctrl.mean():.4f} | treatment {treat.mean():.4f}")
    log(f"  diff {result['diff']:+.4f}  "
        f"95% CI [{result['ci_low']:+.4f}, {result['ci_high']:+.4f}], p = {result['p']:.3f}")
    log("  No degradation detected - the nudge did not create support load."
        if result["p"] >= ALPHA
        else "  Guardrail moved - escalate before shipping.")


def sensitivity(control: pd.DataFrame, treatment: pd.DataFrame) -> None:
    """Heavy-tailed money metrics deserve a robustness check."""
    section("8. Sensitivity and power")
    ctrl = control["deposits_30d"].to_numpy()
    treat = treatment["deposits_30d"].to_numpy()

    cap = np.percentile(np.concatenate([ctrl, treat]), 99)
    win = welch_test(np.minimum(treat, cap), np.minimum(ctrl, cap))
    log(f"  winsorised at p99 (${cap:,.0f}): lift ${win['diff']:+,.2f}, p = {win['p']:.5f}")

    u_stat, u_p = stats.mannwhitneyu(treat, ctrl, alternative="two-sided")
    log(f"  Mann-Whitney U (distribution-free): p = {u_p:.5f}")

    n_per_arm = min(ctrl.size, treat.size)
    sigma = np.std(np.concatenate([ctrl, treat]), ddof=1)
    z_alpha = stats.norm.ppf(1 - ALPHA / 2)
    z_power = stats.norm.ppf(0.80)
    mde = (z_alpha + z_power) * np.sqrt(2 * sigma**2 / n_per_arm)
    log(f"  MDE at 80% power, n = {n_per_arm:,}/arm: ${mde:,.2f} "
        f"({mde / ctrl.mean():.2%} of control mean)")
    log("  The observed effect clears the MDE, so the test was adequately powered."
        if abs(treat.mean() - ctrl.mean()) > mde
        else "  Observed effect is below the MDE - treat as underpowered.")


def make_charts(cuped_result: dict, bayes: dict) -> None:
    combined = cuped_result["series"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    ax = axes[0]
    for variant, colour in [("control", "#7f8c8d"), ("treatment", "#2e86de")]:
        values = combined.loc[combined["variant"] == variant, "deposits_30d"]
        ax.hist(values, bins=60, range=(0, 1500), alpha=0.55, label=variant, color=colour)
    ax.set_title("30-day deposits by variant")
    ax.set_xlabel("deposits ($)")
    ax.set_ylabel("clients")
    ax.legend()

    ax = axes[1]
    ax.hist(combined["deposits_30d"], bins=60, range=(0, 1500),
            alpha=0.55, label="raw", color="#7f8c8d")
    ax.hist(combined["deposits_cuped"], bins=60, range=(0, 1500),
            alpha=0.55, label="CUPED-adjusted", color="#10ac84")
    ax.set_title("CUPED variance reduction")
    ax.set_xlabel("deposits ($)")
    ax.legend()

    ax = axes[2]
    ax.hist(bayes["post_c"] * 100, bins=90, alpha=0.6, label="control", color="#7f8c8d")
    ax.hist(bayes["post_t"] * 100, bins=90, alpha=0.6, label="treatment", color="#2e86de")
    ax.set_title(f"Posterior auto-deposit rate\nP(treatment better) = {bayes['prob_better']:.1%}")
    ax.set_xlabel("setup rate (%)")
    ax.legend()

    fig.tight_layout()
    fig.savefig(OUT_DIR / "experiment_analysis.png", dpi=130)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    frame = pd.read_csv(DATA_DIR / "experiment.csv")
    control = frame[frame["variant"] == "control"]
    treatment = frame[frame["variant"] == "treatment"]

    log("EXPERIMENT: recurring deposit nudge")
    log("=" * 70)
    log(f"Population: {len(frame):,} funded clients with 60+ days tenure")

    srm_check(frame)
    balance_check(control, treatment)
    naive = primary_metric(control, treatment)
    cuped_result = cuped(control, treatment, naive)
    binary = secondary_metric(control, treatment)
    bayes = bayesian_view(binary, rng)
    guardrail(control, treatment)
    sensitivity(control, treatment)

    section("Recommendation")
    log("  Ship the nudge. The primary metric moved by a statistically and")
    log("  practically meaningful amount, CUPED confirms it with a tighter")
    log("  interval, the secondary metric agrees, and the support guardrail")
    log("  is flat. Next step would be a holdback to measure durability past")
    log("  30 days, since a one-time nudge can pull deposits forward rather")
    log("  than create new ones.")

    make_charts(cuped_result, bayes)
    (OUT_DIR / "experiment_results.txt").write_text("\n".join(report))
    print("\nSaved outputs/experiment_results.txt and outputs/experiment_analysis.png")


if __name__ == "__main__":
    main()
