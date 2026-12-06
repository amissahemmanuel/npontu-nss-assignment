-- Business Q: How does churn vary by tenure band and region?
-- Techniques: CTE, joins, filtering, grouping, conditional aggregation
-- :workspace_id, :prediction_date

WITH base AS (
    SELECT
        c.{{ cols.customers.customer_id }},
        c.{{ cols.customers.region }},
        CAST(julianday(:prediction_date) - julianday(c.{{ cols.customers.signup_date }}) AS INTEGER) AS tenure_days,
        CASE
            WHEN s.{{ cols.subscriptions.end_date }} IS NOT NULL
             AND s.{{ cols.subscriptions.end_date }} > :prediction_date
             AND julianday(s.{{ cols.subscriptions.end_date }}) - julianday(:prediction_date) <= 30
            THEN 1 ELSE 0
        END AS churned_30d
    FROM {{ tables.customers }} c
    JOIN {{ tables.subscriptions }} s
      ON s.workspace_id = c.workspace_id
     AND s.{{ cols.customers.customer_id }} = c.{{ cols.customers.customer_id }}
    WHERE c.workspace_id = :workspace_id
      AND s.{{ cols.subscriptions.start_date }} <= :prediction_date
      AND NOT (s.{{ cols.subscriptions.end_date }} IS NOT NULL AND s.{{ cols.subscriptions.end_date }} <= :prediction_date)
)
SELECT
    CASE
        WHEN tenure_days < 90 THEN '0-3 months'
        WHEN tenure_days < 180 THEN '3-6 months'
        WHEN tenure_days < 365 THEN '6-12 months'
        ELSE '12+ months'
    END AS tenure_band,
    {{ cols.customers.region }},
    COUNT(*) AS customers,
    SUM(churned_30d) AS churned,
    ROUND(100.0 * AVG(churned_30d), 2) AS churn_rate_pct
FROM base
GROUP BY tenure_band, {{ cols.customers.region }}
ORDER BY tenure_band, churn_rate_pct DESC;