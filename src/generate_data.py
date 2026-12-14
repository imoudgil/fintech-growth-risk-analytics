"""
Synthetic retail-investing platform dataset.

Simulates the kind of data a consumer fintech generates: clients acquired
through different channels, funding and deposit behaviour, an onboarding
experiment, a self-selected feature rollout, and a stream of money-movement
transactions carrying a small fraction of fraud.

The generator is written so every downstream analysis has a KNOWN ground
truth to be measured against:

  - Experiment ("recurring deposit nudge"):
        true average treatment effect on 30-day deposits   = +$18.00
        true lift on auto-deposit setup rate               = +2.5pp
        guardrail (support tickets)                        = no effect
  - Feature rollout ("round-ups", self-selected adoption):
        true average treatment effect on the treated (ATT) = +$25.00/month
        naive adopter-vs-non-adopter comparison is heavily biased upward
        because engaged clients are far more likely to adopt.
  - Fraud: labels are generated from a latent risk score built out of
        observable features, so a model should be able to recover signal
        without the label ever being directly leaked into a feature.

Outputs (written to ../data):
    clients.csv           client dimension
    experiment.csv        randomised A/B assignment + pre/post metrics
    rollout.csv           observational feature-adoption panel
    transactions.csv      money-movement events with fraud labels

Run:  python src/generate_data.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 7
N_CLIENTS = 60_000
N_TRANSACTIONS = 200_000

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"

SIGNUP_START = pd.Timestamp("2024-01-01")
SIGNUP_END = pd.Timestamp("2025-06-30")

# Ground truth the analysis scripts are trying to recover.
TRUE_DEPOSIT_ATE = 18.00
TRUE_AUTODEPOSIT_LIFT = 0.025
TRUE_ROLLOUT_ATT = 25.00

CHANNELS = {
    #  name          share   funding propensity   engagement shift
    "organic": (0.30, 0.62, 0.10),
    "referral": (0.14, 0.71, 0.18),
    "paid_search": (0.22, 0.54, 0.00),
    "paid_social": (0.24, 0.44, -0.10),
    "affiliate": (0.10, 0.49, -0.04),
}

PROVINCES = {
    "ON": 0.39,
    "QC": 0.18,
    "BC": 0.15,
    "AB": 0.13,
    "MB": 0.04,
    "SK": 0.03,
    "NS": 0.03,
    "NB": 0.02,
    "NL": 0.02,
    "Other": 0.01,
}

AGE_BANDS = {
    "18-24": 0.17,
    "25-34": 0.34,
    "35-44": 0.24,
    "45-54": 0.14,
    "55+": 0.11,
}


def _logistic(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def build_clients(rng: np.random.Generator) -> pd.DataFrame:
    """Client dimension with a latent engagement score driving all behaviour."""
    channel_names = list(CHANNELS)
    channel_shares = np.array([CHANNELS[c][0] for c in channel_names])
    channel = rng.choice(channel_names, size=N_CLIENTS, p=channel_shares)

    fund_propensity = np.array([CHANNELS[c][1] for c in channel])
    engagement_shift = np.array([CHANNELS[c][2] for c in channel])

    span_days = (SIGNUP_END - SIGNUP_START).days
    signup_offset = rng.integers(0, span_days + 1, size=N_CLIENTS)
    signup_date = SIGNUP_START + pd.to_timedelta(signup_offset, unit="D")

    age_band = rng.choice(list(AGE_BANDS), size=N_CLIENTS, p=list(AGE_BANDS.values()))
    province = rng.choice(list(PROVINCES), size=N_CLIENTS, p=list(PROVINCES.values()))

    # Latent engagement in [0, 1]: the single hidden driver of funding,
    # deposit size, feature adoption and retention. Never exported directly
    # in a way the models can cheat with -- it is the confounder the causal
    # analysis has to control for using observables.
    age_effect = pd.Series(age_band).map(
        {"18-24": -0.06, "25-34": 0.04, "35-44": 0.08, "45-54": 0.05, "55+": 0.00}
    ).to_numpy()
    engagement = np.clip(
        rng.beta(2.2, 2.2, size=N_CLIENTS) + engagement_shift + age_effect, 0.02, 0.99
    )

    funded = rng.random(N_CLIENTS) < (fund_propensity * (0.55 + 0.75 * engagement))

    tenure_days = (pd.Timestamp("2025-07-01") - signup_date).days

    return pd.DataFrame(
        {
            "client_id": np.arange(1, N_CLIENTS + 1),
            "signup_date": signup_date,
            "signup_month": signup_date.to_period("M").astype(str),
            "acquisition_channel": channel,
            "province": province,
            "age_band": age_band,
            "tenure_days": tenure_days,
            "engagement_score": np.round(engagement, 4),
            "is_funded": funded.astype(int),
        }
    )


def build_experiment(clients: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Randomised 50/50 test of a recurring-deposit nudge on funded clients.

    Primary metric   : deposits_30d (continuous, right-skewed)
    Secondary metric : autodeposit_setup (binary)
    Guardrail        : support_tickets_30d (must not degrade)
    Covariate        : deposits_prior_30d, used later for CUPED adjustment
    """
    eligible = clients[
        (clients["is_funded"] == 1) & (clients["tenure_days"] >= 60)
    ].copy()
    n = len(eligible)

    variant = rng.choice(["control", "treatment"], size=n, p=[0.5, 0.5])
    engagement = eligible["engagement_score"].to_numpy()

    # A client's own deposit level persists across periods, which is exactly
    # what makes the pre-period a useful CUPED covariate.
    client_level = np.exp(4.2 + 2.1 * engagement)
    deposits_prior = client_level * rng.lognormal(0.0, 0.55, size=n)

    treated = (variant == "treatment").astype(float)
    deposits_post = (
        0.72 * deposits_prior
        + 0.28 * client_level
        + TRUE_DEPOSIT_ATE * treated
        + rng.normal(0.0, 95.0, size=n)
    )
    deposits_post = np.clip(deposits_post, 0.0, None)

    base_autodeposit = _logistic(-1.9 + 2.4 * engagement)
    autodeposit = rng.random(n) < np.clip(
        base_autodeposit + TRUE_AUTODEPOSIT_LIFT * treated, 0.0, 1.0
    )

    # Guardrail with genuinely zero effect -- the analysis should fail to
    # reject the null here, which is the point of including it.
    support_tickets = rng.poisson(0.11 + 0.05 * (1 - engagement), size=n)

    return pd.DataFrame(
        {
            "client_id": eligible["client_id"].to_numpy(),
            "variant": variant,
            "acquisition_channel": eligible["acquisition_channel"].to_numpy(),
            "province": eligible["province"].to_numpy(),
            "age_band": eligible["age_band"].to_numpy(),
            "deposits_prior_30d": np.round(deposits_prior, 2),
            "deposits_30d": np.round(deposits_post, 2),
            "autodeposit_setup": autodeposit.astype(int),
            "support_tickets_30d": support_tickets,
        }
    )


def build_rollout(clients: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Observational panel for a self-selected 'round-ups' feature.

    Adoption is driven by engagement and tenure, the same things that drive
    deposits. A naive adopter-vs-non-adopter difference therefore overstates
    the effect badly; matching plus difference-in-differences should land
    close to the true ATT.
    """
    funded = clients[clients["is_funded"] == 1].copy()
    n = len(funded)
    engagement = funded["engagement_score"].to_numpy()
    tenure = funded["tenure_days"].to_numpy()

    adopt_logit = -2.6 + 4.1 * engagement + 0.0016 * tenure
    adopted = rng.random(n) < _logistic(adopt_logit)

    monthly_level = np.exp(4.3 + 2.0 * engagement)
    deposits_pre = np.clip(
        monthly_level + rng.normal(0.0, 30.0, size=n), 0.0, None
    )
    # The post-period trend is larger for higher-value clients. That breaks the
    # parallel-trends assumption, so a plain difference-in-differences is still
    # biased and the estimator has to condition on observables as well.
    trend = 12.0 + 0.09 * monthly_level
    deposits_post = np.clip(
        0.80 * deposits_pre
        + 0.20 * monthly_level
        + trend
        + TRUE_ROLLOUT_ATT * adopted
        + rng.normal(0.0, 60.0, size=n),
        0.0,
        None,
    )

    return pd.DataFrame(
        {
            "client_id": funded["client_id"].to_numpy(),
            "acquisition_channel": funded["acquisition_channel"].to_numpy(),
            "province": funded["province"].to_numpy(),
            "age_band": funded["age_band"].to_numpy(),
            "tenure_days": tenure,
            "sessions_prior_30d": rng.poisson(2.0 + 16.0 * engagement, size=n),
            "adopted_roundups": adopted.astype(int),
            "deposits_pre": np.round(deposits_pre, 2),
            "deposits_post": np.round(deposits_post, 2),
        }
    )


def build_transactions(clients: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Money-movement events with a small, learnable fraud signal."""
    funded_ids = clients.loc[clients["is_funded"] == 1, "client_id"].to_numpy()
    client_idx = rng.choice(funded_ids, size=N_TRANSACTIONS, replace=True)

    lookup = clients.set_index("client_id")
    tenure = lookup.loc[client_idx, "tenure_days"].to_numpy()
    channel = lookup.loc[client_idx, "acquisition_channel"].to_numpy()

    txn_type = rng.choice(
        ["deposit", "withdrawal", "transfer_out", "bill_payment"],
        size=N_TRANSACTIONS,
        p=[0.46, 0.24, 0.18, 0.12],
    )
    amount = np.round(rng.lognormal(4.9, 1.15, size=N_TRANSACTIONS), 2)
    amount_zscore = np.round(rng.normal(0.0, 1.0, size=N_TRANSACTIONS), 3)
    hour_of_day = rng.integers(0, 24, size=N_TRANSACTIONS)
    device_age_days = rng.integers(0, 900, size=N_TRANSACTIONS)
    is_new_payee = rng.random(N_TRANSACTIONS) < 0.18
    txns_last_24h = rng.poisson(1.4, size=N_TRANSACTIONS)
    failed_logins_7d = rng.poisson(0.25, size=N_TRANSACTIONS)
    country_mismatch = rng.random(N_TRANSACTIONS) < 0.03

    # Latent risk: new device + new payee + odd hours + velocity + outsized
    # amount relative to the client's own history + young account.
    risk = (
        -7.72
        + 2.90 * (device_age_days < 3)
        + 1.70 * is_new_payee
        + 1.25 * ((hour_of_day >= 1) & (hour_of_day <= 5))
        + 0.75 * np.clip(txns_last_24h - 2, 0, None)
        + 1.15 * np.clip(amount_zscore, 0, None)
        + 2.30 * country_mismatch
        + 1.05 * np.clip(failed_logins_7d - 1, 0, None)
        + 1.60 * (tenure < 45)
        + 0.45 * (txn_type == "transfer_out")
        + 0.00060 * np.clip(amount - 500, 0, None)
    )
    is_fraud = rng.random(N_TRANSACTIONS) < _logistic(risk)

    txn_date = pd.Timestamp("2025-01-01") + pd.to_timedelta(
        rng.integers(0, 181, size=N_TRANSACTIONS), unit="D"
    )

    return pd.DataFrame(
        {
            "transaction_id": np.arange(1, N_TRANSACTIONS + 1),
            "client_id": client_idx,
            "txn_date": txn_date,
            "txn_type": txn_type,
            "acquisition_channel": channel,
            "amount": amount,
            "amount_zscore_vs_client": amount_zscore,
            "hour_of_day": hour_of_day,
            "device_age_days": device_age_days,
            "is_new_payee": is_new_payee.astype(int),
            "txns_last_24h": txns_last_24h,
            "failed_logins_7d": failed_logins_7d,
            "country_mismatch": country_mismatch.astype(int),
            "account_tenure_days": tenure,
            "is_fraud": is_fraud.astype(int),
        }
    )


def main() -> None:
    rng = np.random.default_rng(SEED)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    clients = build_clients(rng)
    experiment = build_experiment(clients, rng)
    rollout = build_rollout(clients, rng)
    transactions = build_transactions(clients, rng)

    clients.to_csv(DATA_DIR / "clients.csv", index=False)
    experiment.to_csv(DATA_DIR / "experiment.csv", index=False)
    rollout.to_csv(DATA_DIR / "rollout.csv", index=False)
    transactions.to_csv(DATA_DIR / "transactions.csv", index=False)

    print("Generated synthetic dataset")
    print(f"  clients.csv       {len(clients):>7,} rows")
    print(f"  experiment.csv    {len(experiment):>7,} rows")
    print(f"  rollout.csv       {len(rollout):>7,} rows")
    print(f"  transactions.csv  {len(transactions):>7,} rows "
          f"({transactions['is_fraud'].mean():.2%} fraud)")


if __name__ == "__main__":
    main()
