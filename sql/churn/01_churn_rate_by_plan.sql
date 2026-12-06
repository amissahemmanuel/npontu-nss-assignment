-- Business Q: What is the 30-day churn rate by plan?
-- Techniques: CTE, joins, filtering, grouping, conditional aggregation
-- :workspace_id, :prediction_date

WITH active_at_prediction AS (
    SELECT
        s.{{ cols.customers.customer_id }},
        s.{{ cols.plans.plan_code }},
        CASE
            WHEN s.{{ cols.subscriptions.end_date }} IS NOT NULL
             AND s.{{ cols.subscriptions.end_date }} > :prediction_date
             AND julianday(s.{{ cols.subscriptions.end_date }}) - julianday(:prediction_date) <= 30
            THEN 1 ELSE 0
        END AS churned_30d
    FROM {{ tables.subscriptions }} s
    WHERE s.workspace_id = :workspace_id
      AND s.{{ cols.subscriptions.start_date }} <= :prediction_date
      AND (s.{{ cols.subscriptions.end_date }} IS NULL OR s.{{ cols.subscriptions.end_date }} > :prediction_date)
)
SELECT
    p.{{ cols.plans.plan_name }},
    a.{{ cols.plans.plan_code }},
    COUNT(*) AS customers,
    SUM(a.churned_30d) AS churned,
    ROUND(100.0 * SUM(a.churned_30d) / COUNT(*), 2) AS churn_rate_pct,
    ROUND(SUM(CASE WHEN a.churned_30d = 1 THEN p.{{ cols.plans.monthly_price }} ELSE 0 END), 2) AS revenue_lost_ghs
FROM active_at_prediction a
JOIN {{ tables.plans }} p
  ON p.workspace_id = :workspace_id
 AND p.{{ cols.plans.plan_code }} = a.{{ cols.plans.plan_code }}
GROUP BY p.{{ cols.plans.plan_name }}, a.{{ cols.plans.plan_code }}
ORDER BY churn_rate_pct DESC;
