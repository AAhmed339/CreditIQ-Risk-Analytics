-- Analytical queries. Each block starts with "-- name: <id>" so the test suite
-- and scripts can execute them individually.

-- name: portfolio_kpis
SELECT
    COUNT(*)                                  AS clients,
    SUM(default_next_month)                   AS defaults,
    ROUND(AVG(default_next_month), 4)         AS default_rate,
    ROUND(SUM(limit_bal), 0)                  AS total_limit,
    ROUND(SUM(CASE WHEN default_next_month = 1 THEN limit_bal END) / SUM(limit_bal), 4) AS limit_at_risk_share
FROM fact_account;

-- name: default_by_repayment_status
-- Latest-month repayment status is the single strongest signal in this data.
SELECT
    s.pay_status,
    COUNT(*)                            AS clients,
    ROUND(AVG(a.default_next_month), 4) AS default_rate
FROM fact_statement s
JOIN fact_account a ON a.client_id = s.client_id
WHERE s.month_key = (SELECT MAX(month_key) FROM dim_month)
GROUP BY s.pay_status
ORDER BY s.pay_status;

-- name: limit_decile_default
WITH ranked AS (
    SELECT client_id, limit_bal, default_next_month,
           NTILE(10) OVER (ORDER BY limit_bal) AS limit_decile
    FROM fact_account
)
SELECT
    limit_decile,
    MIN(limit_bal)                      AS min_limit,
    MAX(limit_bal)                      AS max_limit,
    COUNT(*)                            AS clients,
    ROUND(AVG(default_next_month), 4)   AS default_rate
FROM ranked
GROUP BY limit_decile
ORDER BY limit_decile;

-- name: utilization_band_default
WITH latest AS (
    SELECT s.client_id, s.bill_amt / a.limit_bal AS utilization, a.default_next_month
    FROM fact_statement s
    JOIN fact_account a ON a.client_id = s.client_id
    WHERE s.month_key = 6
)
SELECT
    CASE
        WHEN utilization <= 0    THEN '0 or credit'
        WHEN utilization < 0.3   THEN '<30%'
        WHEN utilization < 0.6   THEN '30-60%'
        WHEN utilization < 0.9   THEN '60-90%'
        ELSE '90%+'
    END                                  AS utilization_band,
    COUNT(*)                             AS clients,
    ROUND(AVG(default_next_month), 4)    AS default_rate
FROM latest
GROUP BY utilization_band
ORDER BY MIN(utilization);

-- name: delinquency_history_default
-- Number of months (out of 6) with any payment delay vs. next-month default.
WITH delays AS (
    SELECT client_id, SUM(CASE WHEN pay_status > 0 THEN 1 ELSE 0 END) AS months_delayed
    FROM fact_statement
    GROUP BY client_id
)
SELECT
    d.months_delayed,
    COUNT(*)                            AS clients,
    ROUND(AVG(a.default_next_month), 4) AS default_rate
FROM delays d
JOIN fact_account a ON a.client_id = d.client_id
GROUP BY d.months_delayed
ORDER BY d.months_delayed;

-- name: roll_rates
SELECT
    month_key,
    roll_direction,
    COUNT(*) AS clients
FROM v_delinquency_roll
WHERE roll_direction <> 'first'
GROUP BY month_key, roll_direction
ORDER BY month_key, roll_direction;

-- name: segment_lift
-- Segment default rate relative to the portfolio rate (lift > 1 = riskier).
SELECT
    education_name,
    age_band,
    clients,
    default_rate,
    ROUND(default_rate / (SELECT AVG(default_next_month) FROM fact_account), 2) AS lift
FROM v_segment_default
WHERE clients >= 100
ORDER BY lift DESC;

-- name: high_balance_rank
-- Top 10 clients by latest bill within each education group, with their default flag.
SELECT education_name, client_id, bill_amt, default_next_month, rnk
FROM (
    SELECT p.education_name, s.client_id, s.bill_amt, p.default_next_month,
           ROW_NUMBER() OVER (PARTITION BY p.education_name ORDER BY s.bill_amt DESC) AS rnk
    FROM fact_statement s
    JOIN v_client_profile p ON p.client_id = s.client_id
    WHERE s.month_key = 6
)
WHERE rnk <= 10
ORDER BY education_name, rnk;

-- name: monthly_portfolio
SELECT * FROM v_monthly_portfolio ORDER BY month_key;

-- name: integrity_checks
-- Every query should return zero; the test suite asserts this.
SELECT 'clients_without_6_statements' AS check_name, COUNT(*) AS failures
FROM (SELECT client_id FROM fact_statement GROUP BY client_id HAVING COUNT(*) <> 6)
UNION ALL
SELECT 'orphan_accounts', COUNT(*)
FROM fact_account a LEFT JOIN dim_client c ON c.client_id = a.client_id
WHERE c.client_id IS NULL
UNION ALL
SELECT 'negative_payments', COUNT(*) FROM fact_statement WHERE pay_amt < 0;
