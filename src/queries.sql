-- ===========================================================================
-- Business questions a growth / risk data science team actually gets asked.
-- Executed in order by sql_analysis.py against data/platform.db.
-- ===========================================================================

-- Q1: Acquisition quality by channel. Volume is easy to buy; funded rate and
--     deposit value are what tell you whether the spend was worth it.
SELECT
    c.acquisition_channel,
    COUNT(*)                                        AS signups,
    SUM(c.is_funded)                                AS funded_clients,
    ROUND(100.0 * SUM(c.is_funded) / COUNT(*), 1)   AS funded_rate_pct
FROM clients c
GROUP BY c.acquisition_channel
ORDER BY funded_rate_pct DESC;

-- Q2: Signup cohorts by month, with funded rate, to see whether acquisition
--     quality is drifting over time rather than just growing in volume.
SELECT
    c.signup_month,
    COUNT(*)                                        AS signups,
    ROUND(100.0 * SUM(c.is_funded) / COUNT(*), 1)   AS funded_rate_pct
FROM clients c
GROUP BY c.signup_month
ORDER BY c.signup_month;

-- Q3: Where do deposit dollars concentrate? Province-level view of the
--     experiment population, useful for spotting regional skew before
--     generalising any experiment result nationally.
SELECT
    e.province,
    COUNT(*)                            AS clients,
    ROUND(AVG(e.deposits_30d), 2)       AS avg_deposits_30d,
    ROUND(SUM(e.deposits_30d), 2)       AS total_deposits_30d
FROM experiment e
GROUP BY e.province
ORDER BY total_deposits_30d DESC;

-- Q4: Experiment sanity check in SQL before any statistics get run.
--     Roughly equal counts per variant, and a first look at the metrics.
SELECT
    e.variant,
    COUNT(*)                                            AS clients,
    ROUND(AVG(e.deposits_prior_30d), 2)                 AS avg_deposits_pre,
    ROUND(AVG(e.deposits_30d), 2)                       AS avg_deposits_post,
    ROUND(100.0 * AVG(e.autodeposit_setup), 2)          AS autodeposit_rate_pct,
    ROUND(AVG(e.support_tickets_30d), 4)                AS avg_support_tickets
FROM experiment e
GROUP BY e.variant;

-- Q5: Fraud rate and exposed dollars by transaction type. Rate alone is
--     misleading -- transfer_out can be rarer but far more expensive.
SELECT
    t.txn_type,
    COUNT(*)                                            AS txns,
    SUM(t.is_fraud)                                     AS fraud_txns,
    ROUND(100.0 * SUM(t.is_fraud) / COUNT(*), 3)        AS fraud_rate_pct,
    ROUND(SUM(CASE WHEN t.is_fraud = 1 THEN t.amount ELSE 0 END), 2)
                                                        AS fraud_dollars
FROM transactions t
GROUP BY t.txn_type
ORDER BY fraud_dollars DESC;

-- Q6: Fraud concentration by account age. If young accounts carry most of the
--     loss, onboarding controls matter more than transaction-time scoring.
SELECT
    CASE
        WHEN t.account_tenure_days <  45 THEN '0-44 days'
        WHEN t.account_tenure_days < 120 THEN '45-119 days'
        WHEN t.account_tenure_days < 270 THEN '120-269 days'
        ELSE '270+ days'
    END                                                 AS tenure_bucket,
    COUNT(*)                                            AS txns,
    ROUND(100.0 * SUM(t.is_fraud) / COUNT(*), 3)        AS fraud_rate_pct,
    ROUND(SUM(CASE WHEN t.is_fraud = 1 THEN t.amount ELSE 0 END), 2)
                                                        AS fraud_dollars
FROM transactions t
GROUP BY tenure_bucket
ORDER BY fraud_rate_pct DESC;

-- Q7: Adoption of the round-ups feature by channel, with the naive
--     adopter-vs-non-adopter deposit gap. This is deliberately the WRONG
--     causal estimate -- causal_analysis.py exists to correct it.
SELECT
    r.acquisition_channel,
    COUNT(*)                                                        AS funded_clients,
    ROUND(100.0 * AVG(r.adopted_roundups), 1)                       AS adoption_rate_pct,
    ROUND(AVG(CASE WHEN r.adopted_roundups = 1 THEN r.deposits_post END)
        - AVG(CASE WHEN r.adopted_roundups = 0 THEN r.deposits_post END), 2)
                                                                    AS naive_gap
FROM rollout r
GROUP BY r.acquisition_channel
ORDER BY adoption_rate_pct DESC;
