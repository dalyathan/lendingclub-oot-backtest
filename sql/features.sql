-- Cohort: 36-month loans issued 2010-01 .. 2015-12 with a RESOLVED outcome (all matured before the data ends, 2018Q4).
-- Features use origination-time information only. grade / int_rate (LendingClub's own underwriting output) and every
-- post-origination column are kept ONLY as evaluation columns (prefixed eval_), never as model features.
CREATE SCHEMA IF NOT EXISTS feat;

DROP TABLE IF EXISTS feat.cohort;
CREATE TABLE feat.cohort AS
SELECT
       to_date(issue_d, 'Mon-YYYY')                                   AS issue_month,
       (loan_status IN ('Charged Off', 'Default'))::int               AS target,
       left(zip_code, 3)                                              AS zip3,
       *
FROM raw.loans
WHERE term = ' 36 months'
  AND loan_status IN ('Fully Paid', 'Charged Off', 'Default')
  AND to_date(issue_d, 'Mon-YYYY') BETWEEN DATE '2010-01-01' AND DATE '2015-12-01';

-- As-of zip3 history: cumulative resolved outcomes by (zip3, issue month)
DROP TABLE IF EXISTS feat.zip_cum;
CREATE TABLE feat.zip_cum AS
SELECT zip3, issue_month,
       sum(n)   OVER w AS cum_n,
       sum(bad) OVER w AS cum_bad
FROM (SELECT zip3, issue_month, count(*) n, sum(target) bad FROM feat.cohort GROUP BY 1, 2) m
WINDOW w AS (PARTITION BY zip3 ORDER BY issue_month);
CREATE INDEX ON feat.zip_cum (zip3, issue_month);

DROP TABLE IF EXISTS feat.model_table;
CREATE TABLE feat.model_table AS
SELECT c.id, c.issue_month, c.target,
       -- application
       c.loan_amnt, c.installment, c.annual_inc, c.dti,
       c.loan_amnt / NULLIF(c.annual_inc, 0)                                  AS loan_to_income,
       c.installment * 12 / NULLIF(c.annual_inc, 0)                           AS payment_to_income,
       (c.fico_range_low + c.fico_range_high) / 2.0                           AS fico,
       NULLIF(regexp_replace(c.emp_length, '[^0-9]', '', 'g'), '')::int
         * CASE WHEN c.emp_length IS NULL THEN NULL ELSE 1 END                AS emp_years,
       c.home_ownership, c.verification_status, c.purpose, c.addr_state,
       c.initial_list_status, c.application_type,
       -- credit bureau at origination
       (c.issue_month - to_date(c.earliest_cr_line, 'Mon-YYYY')) / 365.25     AS credit_history_years,
       c.delinq_2yrs, c.inq_last_6mths, c.mths_since_last_delinq, c.mths_since_last_record,
       c.open_acc, c.pub_rec, c.revol_bal, c.revol_util, c.total_acc, c.mort_acc,
       c.pub_rec_bankruptcies, c.collections_12_mths_ex_med,
       c.revol_bal / NULLIF(c.annual_inc, 0)                                  AS revol_bal_to_income,
       -- as-of geographic history (outcomes already observable at issue date)
       z.cum_n                                                                AS zip_hist_n,
       CASE WHEN z.cum_n >= 30 THEN z.cum_bad / z.cum_n END                   AS zip_hist_bad_rate,
       -- evaluation-only columns
       c.funded_amnt AS eval_funded, c.total_pymnt AS eval_total_pymnt, c.grade AS eval_grade, c.int_rate AS eval_int_rate
FROM feat.cohort c
LEFT JOIN LATERAL (
    SELECT cum_n, cum_bad FROM feat.zip_cum zc
    WHERE zc.zip3 = c.zip3 AND zc.issue_month <= c.issue_month - INTERVAL '37 months'
    ORDER BY zc.issue_month DESC LIMIT 1) z ON true;
