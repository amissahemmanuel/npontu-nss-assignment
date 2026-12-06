-- Business Q: How has billed subscription revenue changed by month?
-- Techniques: joins, filtering, aggregation, window function.
-- :workspace_id, :prediction_date
WITH monthly AS (
    SELECT
        strftime('%Y-%m', b.{{ cols.billing_transactions.txn_date }}) AS month,
        COUNT(*) AS invoices,
        SUM(CASE WHEN b.{{ cols.billing_transactions.amount }} > 0 THEN b.{{ cols.billing_transactions.amount }} ELSE 0 END) AS billed_revenue_ghs
    FROM {{ tables.billing_transactions }} b
    WHERE b.workspace_id = :workspace_id
      AND b.{{ cols.billing_transactions.txn_date }} <= :prediction_date
    GROUP BY strftime('%Y-%m', b.{{ cols.billing_transactions.txn_date }})
), trend AS (
    SELECT
        month,
        invoices,
        ROUND(billed_revenue_ghs, 2) AS billed_revenue_ghs,
        LAG(billed_revenue_ghs) OVER (ORDER BY month) AS prior_month_revenue
    FROM monthly
)
SELECT
    month,
    invoices,
    billed_revenue_ghs,
    ROUND(billed_revenue_ghs - prior_month_revenue, 2) AS mom_change_ghs,
    ROUND(100.0 * (billed_revenue_ghs - prior_month_revenue)
        / NULLIF(prior_month_revenue, 0), 2) AS mom_change_pct
FROM trend
ORDER BY month;
