-- Reporting views consumed by the dashboard and the Power BI model.

CREATE VIEW v_client_profile AS
SELECT
    c.client_id,
    c.sex,
    e.education_name,
    m.marriage_name,
    c.age,
    c.age_band,
    a.limit_bal,
    a.default_next_month
FROM dim_client c
JOIN fact_account a  ON a.client_id = c.client_id
JOIN dim_education e ON e.education_key = c.education_key
JOIN dim_marriage m  ON m.marriage_key = c.marriage_key;

CREATE VIEW v_segment_default AS
SELECT
    education_name,
    age_band,
    COUNT(*)                              AS clients,
    SUM(default_next_month)               AS defaults,
    ROUND(AVG(default_next_month), 4)     AS default_rate,
    ROUND(AVG(limit_bal), 0)              AS avg_limit
FROM v_client_profile
GROUP BY education_name, age_band;

-- A payment in month m settles the statement of month m-1, so the collection
-- ratio divides this month's payments by last month's positive balances.
CREATE VIEW v_monthly_portfolio AS
WITH monthly AS (
    SELECT
        d.month_key,
        d.month_label,
        COUNT(*)                                                  AS accounts,
        SUM(s.bill_amt)                                           AS total_billed,
        SUM(CASE WHEN s.bill_amt > 0 THEN s.bill_amt ELSE 0 END)  AS positive_billed,
        SUM(s.pay_amt)                                            AS total_paid,
        AVG(CASE WHEN s.pay_status > 0 THEN 1.0 ELSE 0.0 END)     AS delinquency_rate
    FROM fact_statement s
    JOIN dim_month d ON d.month_key = s.month_key
    GROUP BY d.month_key, d.month_label
)
SELECT
    month_key,
    month_label,
    accounts,
    ROUND(total_billed, 0)  AS total_billed,
    ROUND(total_paid, 0)    AS total_paid,
    ROUND(total_paid / NULLIF(LAG(positive_billed) OVER (ORDER BY month_key), 0), 4) AS collection_ratio,
    ROUND(delinquency_rate, 4) AS delinquency_rate
FROM monthly;

-- Month-over-month movement of each client's delinquency status.
CREATE VIEW v_delinquency_roll AS
SELECT
    client_id,
    month_key,
    pay_status,
    LAG(pay_status) OVER (PARTITION BY client_id ORDER BY month_key) AS prev_status,
    CASE
        WHEN LAG(pay_status) OVER (PARTITION BY client_id ORDER BY month_key) IS NULL THEN 'first'
        WHEN pay_status > LAG(pay_status) OVER (PARTITION BY client_id ORDER BY month_key)
             AND pay_status > 0 THEN 'worsened'
        WHEN pay_status < LAG(pay_status) OVER (PARTITION BY client_id ORDER BY month_key)
             AND LAG(pay_status) OVER (PARTITION BY client_id ORDER BY month_key) > 0 THEN 'cured'
        ELSE 'stable'
    END AS roll_direction
FROM fact_statement;
