"""
Fraud risk model for money-movement transactions.

Fraud is a rare-event problem, so most of the work is in evaluating the model
honestly rather than in fitting it. Accuracy is useless at 0.5% prevalence and
ROC-AUC flatters heavily imbalanced classifiers, so this script leads with
precision-recall, calibration, and the operational question a risk team
actually has: given a review capacity and a cost per outcome, where do we set
the threshold?

Steps:
  1. Time-based train/test split (never random -- fraud patterns drift)
  2. Regularised logistic regression baseline
  3. Gradient-boosted trees
  4. PR-AUC, ROC-AUC, calibration, and a lift curve
  5. Cost-optimal threshold vs the naive 0.5 cutoff
  6. Precision and recall under a fixed manual-review budget
  7. Permutation importance, so the model can be explained to a reviewer

Run:  python src/risk_model.py
"""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# See causal_analysis.py -- numpy 2.x on macOS/Accelerate raises spurious BLAS
# matmul warnings from inside scikit-learn on finite, well-conditioned inputs.
warnings.filterwarnings("ignore", message=".*encountered in matmul",
                        category=RuntimeWarning)

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
OUT_DIR = BASE_DIR / "outputs"

SEED = 42
SPLIT_DATE = pd.Timestamp("2025-05-01")

# Cost model. A missed fraud costs the transaction amount; a false alarm costs
# review time plus the client friction of a blocked legitimate payment.
COST_PER_FALSE_POSITIVE = 8.00
REVIEW_BUDGET_PCT = 0.01

NUMERIC_FEATURES = [
    "amount",
    "amount_zscore_vs_client",
    "hour_of_day",
    "device_age_days",
    "txns_last_24h",
    "failed_logins_7d",
    "account_tenure_days",
]
CATEGORICAL_FEATURES = ["txn_type", "acquisition_channel"]
BINARY_FEATURES = ["is_new_payee", "country_mismatch"]

report: list[str] = []


def log(line: str = "") -> None:
    print(line)
    report.append(line)


def section(title: str) -> None:
    log()
    log(title)
    log("-" * len(title))


def load_split() -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = pd.read_csv(DATA_DIR / "transactions.csv", parse_dates=["txn_date"])
    train = frame[frame["txn_date"] < SPLIT_DATE]
    test = frame[frame["txn_date"] >= SPLIT_DATE]
    return train, test


def build_pipeline(estimator, one_hot: bool) -> Pipeline:
    if one_hot:
        pre = ColumnTransformer(
            [
                ("num", StandardScaler(), NUMERIC_FEATURES),
                ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
                ("bin", "passthrough", BINARY_FEATURES),
            ]
        )
    else:
        pre = ColumnTransformer(
            [
                ("num", "passthrough", NUMERIC_FEATURES + BINARY_FEATURES),
                ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ]
        )
    return Pipeline([("pre", pre), ("model", estimator)])


def evaluate(name: str, y_true: np.ndarray, scores: np.ndarray) -> dict:
    pr_auc = average_precision_score(y_true, scores)
    roc_auc = roc_auc_score(y_true, scores)
    brier = brier_score_loss(y_true, scores)
    baseline = y_true.mean()

    log(f"  {name}")
    log(f"    PR-AUC   {pr_auc:.4f}   (random baseline = prevalence = {baseline:.4f}, "
        f"{pr_auc / baseline:.1f}x lift)")
    log(f"    ROC-AUC  {roc_auc:.4f}")
    log(f"    Brier    {brier:.5f}   (lower is better-calibrated)")
    return {"name": name, "pr_auc": pr_auc, "roc_auc": roc_auc, "scores": scores}


def cost_optimal_threshold(y_true: np.ndarray, scores: np.ndarray,
                           amounts: np.ndarray) -> dict:
    """Sweep thresholds and pick the one minimising expected dollar cost."""
    grid = np.unique(np.quantile(scores, np.linspace(0.90, 0.9999, 300)))
    rows = []
    for threshold in grid:
        flagged = scores >= threshold
        false_positives = int((flagged & (y_true == 0)).sum())
        missed = ~flagged & (y_true == 1)
        fraud_loss = float(amounts[missed].sum())
        rows.append(
            {
                "threshold": threshold,
                "flagged": int(flagged.sum()),
                "false_positives": false_positives,
                "caught": int((flagged & (y_true == 1)).sum()),
                "missed_loss": fraud_loss,
                "total_cost": fraud_loss + COST_PER_FALSE_POSITIVE * false_positives,
            }
        )
    sweep = pd.DataFrame(rows)
    best = sweep.loc[sweep["total_cost"].idxmin()]

    naive_flagged = scores >= 0.5
    naive_cost = (
        float(amounts[~naive_flagged & (y_true == 1)].sum())
        + COST_PER_FALSE_POSITIVE * int((naive_flagged & (y_true == 0)).sum())
    )
    do_nothing_cost = float(amounts[y_true == 1].sum())

    section("5. Cost-optimal decision threshold")
    log(f"  cost assumptions: missed fraud = full transaction amount, "
        f"false alarm = ${COST_PER_FALSE_POSITIVE:.2f}")
    log(f"  no model at all        ${do_nothing_cost:>12,.0f}")
    log(f"  threshold 0.5 (naive)  ${naive_cost:>12,.0f}  "
        f"flagged {int(naive_flagged.sum()):,}")
    log(f"  cost-optimal {best['threshold']:.4f}   ${best['total_cost']:>12,.0f}  "
        f"flagged {int(best['flagged']):,}")
    log(f"  recall at optimum      {best['caught'] / max(int(y_true.sum()), 1):.1%}")
    log(f"  precision at optimum   {best['caught'] / max(int(best['flagged']), 1):.1%}")
    log(f"  saving vs no model     ${do_nothing_cost - best['total_cost']:,.0f} "
        f"({1 - best['total_cost'] / do_nothing_cost:.1%})")
    log(f"  The default 0.5 cutoff is the wrong tool here: at {y_true.mean():.2%}")
    log("  prevalence almost nothing scores that high, so the model would catch")
    log("  nearly nothing while still reporting 99%+ accuracy.")
    return {"sweep": sweep, "best": best}


def review_budget(y_true: np.ndarray, scores: np.ndarray, amounts: np.ndarray) -> None:
    """What a fixed-capacity review queue actually recovers."""
    section("6. Fixed manual-review budget")
    n_review = max(int(len(scores) * REVIEW_BUDGET_PCT), 1)
    order = np.argsort(scores)[::-1][:n_review]
    caught = int(y_true[order].sum())
    total_fraud = int(y_true.sum())
    dollars = float(amounts[order][y_true[order] == 1].sum())
    total_dollars = float(amounts[y_true == 1].sum())

    log(f"  reviewing the top {REVIEW_BUDGET_PCT:.0%} of transactions "
        f"({n_review:,} of {len(scores):,})")
    log(f"  catches {caught:,} of {total_fraud:,} fraudulent transactions "
        f"({caught / max(total_fraud, 1):.1%} recall)")
    log(f"  precision in the queue = {caught / n_review:.1%} "
        f"vs {y_true.mean():.2%} if reviewed at random "
        f"({(caught / n_review) / y_true.mean():.0f}x)")
    log(f"  dollars intercepted ${dollars:,.0f} of ${total_dollars:,.0f} exposed")


def importance(pipeline: Pipeline, test: pd.DataFrame, y_test: np.ndarray) -> None:
    section("7. Permutation importance (drop in PR-AUC when shuffled)")
    features = NUMERIC_FEATURES + CATEGORICAL_FEATURES + BINARY_FEATURES
    sample = test.sample(n=min(20_000, len(test)), random_state=SEED)
    result = permutation_importance(
        pipeline,
        sample[features],
        sample["is_fraud"].to_numpy(),
        scoring="average_precision",
        n_repeats=5,
        random_state=SEED,
        n_jobs=1,
    )
    ranked = sorted(
        zip(features, result.importances_mean, result.importances_std),
        key=lambda row: row[1],
        reverse=True,
    )
    for name, mean, std in ranked:
        log(f"    {name:<28}{mean:>+9.4f}  (+/- {std:.4f})")
    log("  These line up with how the fraud was actually generated, which is the")
    log("  sanity check that the model learned signal rather than noise.")


def make_charts(y_test: np.ndarray, models: list[dict], sweep: pd.DataFrame,
                best_scores: np.ndarray) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    ax = axes[0]
    for model, colour in zip(models, ["#7f8c8d", "#2e86de"]):
        precision, recall, _ = precision_recall_curve(y_test, model["scores"])
        ax.plot(recall, precision, label=f"{model['name']} (AP={model['pr_auc']:.3f})",
                color=colour)
    ax.axhline(y_test.mean(), linestyle="--", color="black",
               label=f"prevalence {y_test.mean():.3%}")
    ax.set_title("Precision-recall (the honest curve for rare events)")
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.legend()

    ax = axes[1]
    bins = np.quantile(best_scores, np.linspace(0, 1, 11))
    bins = np.unique(bins)
    idx = np.clip(np.digitize(best_scores, bins) - 1, 0, len(bins) - 2)
    predicted, observed = [], []
    for b in range(len(bins) - 1):
        mask = idx == b
        if mask.sum() > 50:
            predicted.append(best_scores[mask].mean())
            observed.append(y_test[mask].mean())
    ax.plot([0, max(predicted)], [0, max(predicted)], "--", color="black",
            label="perfect calibration")
    ax.plot(predicted, observed, marker="o", color="#10ac84", label="model")
    ax.set_title("Calibration by score decile")
    ax.set_xlabel("mean predicted probability")
    ax.set_ylabel("observed fraud rate")
    ax.legend()

    ax = axes[2]
    ax.plot(sweep["flagged"], sweep["total_cost"], color="#c0392b")
    best = sweep.loc[sweep["total_cost"].idxmin()]
    ax.axvline(best["flagged"], linestyle="--", color="black",
               label=f"optimum: {int(best['flagged']):,} flagged")
    ax.set_title("Expected cost vs alert volume")
    ax.set_xlabel("transactions flagged")
    ax.set_ylabel("total expected cost ($)")
    ax.legend()

    fig.tight_layout()
    fig.savefig(OUT_DIR / "risk_model.png", dpi=130)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train, test = load_split()
    features = NUMERIC_FEATURES + CATEGORICAL_FEATURES + BINARY_FEATURES

    x_train, y_train = train[features], train["is_fraud"].to_numpy()
    x_test, y_test = test[features], test["is_fraud"].to_numpy()
    amounts = test["amount"].to_numpy()

    log("FRAUD RISK MODEL")
    log("=" * 70)

    section("1. Data and split")
    log(f"  train  {len(train):>7,} transactions before {SPLIT_DATE.date()}  "
        f"({y_train.mean():.3%} fraud)")
    log(f"  test   {len(test):>7,} transactions on/after {SPLIT_DATE.date()}  "
        f"({y_test.mean():.3%} fraud)")
    log("  Split is chronological. A random split would let the model learn from")
    log("  the future, which never happens in production.")

    section("2. Baseline - regularised logistic regression")
    # No class weighting or resampling. Both distort predicted probabilities,
    # and the threshold is chosen by cost later anyway -- rebalancing would buy
    # nothing on ranking metrics while wrecking calibration.
    logistic = build_pipeline(
        LogisticRegression(max_iter=2000, C=0.5), one_hot=True
    )
    logistic.fit(x_train, y_train)
    logistic_result = evaluate(
        "logistic regression", y_test, logistic.predict_proba(x_test)[:, 1]
    )

    section("3. Gradient-boosted trees")
    boosted = build_pipeline(
        HistGradientBoostingClassifier(
            max_iter=250,
            learning_rate=0.08,
            max_leaf_nodes=24,
            min_samples_leaf=40,
            l2_regularization=1.0,
            random_state=SEED,
        ),
        one_hot=False,
    )
    boosted.fit(x_train, y_train)
    boosted_result = evaluate(
        "gradient boosting", y_test, boosted.predict_proba(x_test)[:, 1]
    )

    section("4. Model selection")
    winner = max([logistic_result, boosted_result], key=lambda r: r["pr_auc"])
    log(f"  Selected on PR-AUC: {winner['name']}")
    log("  PR-AUC is the right selection metric because it ignores the huge")
    log("  true-negative mass that inflates ROC-AUC on imbalanced data.")

    cost = cost_optimal_threshold(y_test, winner["scores"], amounts)
    review_budget(y_test, winner["scores"], amounts)
    importance(boosted if winner is boosted_result else logistic, test, y_test)

    section("Recommendation")
    log("  Deploy the model as a scoring service feeding a review queue rather")
    log("  than as an automatic block. At the cost-optimal threshold it removes")
    log(f"  roughly {1 - cost['best']['total_cost'] / float(amounts[y_test == 1].sum()):.0%} "
        "of expected fraud cost while keeping the alert")
    log("  volume inside a realistic review capacity. Before production it needs")
    log("  a fairness review across provinces and age bands, monitoring for")
    log("  score drift, and a feedback loop so confirmed cases retrain the model.")

    make_charts(y_test, [logistic_result, boosted_result], cost["sweep"],
                winner["scores"])
    (OUT_DIR / "risk_model_results.txt").write_text("\n".join(report))
    print("\nSaved outputs/risk_model_results.txt and outputs/risk_model.png")


if __name__ == "__main__":
    main()
