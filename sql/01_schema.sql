-- CreditIQ star schema (SQLite dialect).
-- Grain:
--   fact_account   one row per client (credit line + outcome)
--   fact_statement one row per client per statement month (6 per client)

PRAGMA foreign_keys = ON;

DROP VIEW IF EXISTS v_client_profile;
DROP VIEW IF EXISTS v_segment_default;
DROP VIEW IF EXISTS v_monthly_portfolio;
DROP VIEW IF EXISTS v_delinquency_roll;
DROP TABLE IF EXISTS fact_statement;
DROP TABLE IF EXISTS fact_account;
DROP TABLE IF EXISTS dim_client;
DROP TABLE IF EXISTS dim_month;
DROP TABLE IF EXISTS dim_education;
DROP TABLE IF EXISTS dim_marriage;

CREATE TABLE dim_education (
    education_key  INTEGER PRIMARY KEY,
    education_name TEXT NOT NULL UNIQUE
);

CREATE TABLE dim_marriage (
    marriage_key  INTEGER PRIMARY KEY,
    marriage_name TEXT NOT NULL UNIQUE
);

CREATE TABLE dim_month (
    month_key     INTEGER PRIMARY KEY,          -- 1 = Apr-2005 ... 6 = Sep-2005
    month_start   TEXT    NOT NULL UNIQUE,      -- ISO date
    month_label   TEXT    NOT NULL
);

CREATE TABLE dim_client (
    client_id     INTEGER PRIMARY KEY,
    sex           TEXT    NOT NULL CHECK (sex IN ('Male', 'Female')),
    education_key INTEGER NOT NULL REFERENCES dim_education (education_key),
    marriage_key  INTEGER NOT NULL REFERENCES dim_marriage (marriage_key),
    age           INTEGER NOT NULL CHECK (age BETWEEN 18 AND 100),
    age_band      TEXT    NOT NULL
);

CREATE TABLE fact_account (
    client_id          INTEGER PRIMARY KEY REFERENCES dim_client (client_id),
    limit_bal          REAL    NOT NULL CHECK (limit_bal > 0),
    default_next_month INTEGER NOT NULL CHECK (default_next_month IN (0, 1))
);

CREATE TABLE fact_statement (
    client_id   INTEGER NOT NULL REFERENCES dim_client (client_id),
    month_key   INTEGER NOT NULL REFERENCES dim_month (month_key),
    pay_status  INTEGER NOT NULL,   -- -2 no use, -1 paid in full, 0 revolving, k = k months late
    bill_amt    REAL    NOT NULL,
    pay_amt     REAL    NOT NULL CHECK (pay_amt >= 0),
    PRIMARY KEY (client_id, month_key)
);

CREATE INDEX ix_statement_month ON fact_statement (month_key);
CREATE INDEX ix_client_segment ON dim_client (education_key, age_band);
