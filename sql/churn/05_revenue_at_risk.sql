-- Business Q: What recurring revenue is concentrated in higher-risk behavioural segments?
-- Techniques: CTE, joins, conditional aggregation, subquery filter
-- :workspace_id, :prediction_date

WITH active AS (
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
      AND NOT (s.{{ cols.subscriptions.end_date }} IS NOT NULL AND s.{{ cols.subscriptions.end_date }} <= :prediction_date)
),
signals AS (
    SELECT
        a.{{ cols.customers.customer_id }},
        a.{{ cols.plans.plan_code }},
        a.churned_30d,
        p.{{ cols.plans.monthly_price }},
        COALESCE((
            SELECT COUNT(*)
            FROM {{ tables.support_tickets }} t
            WHERE t.workspace_id = :workspace_id
              AND t.{{ cols.customers.customer_id }} = a.{{ cols.customers.customer_id }}
              AND t.{{ cols.support_tickets.opened_at }} <= :prediction_date
              AND t.{{ cols.support_tickets.opened_at }} > date(:prediction_date, '-90 days')
        ), 0) AS tickets_90d,
        COALESCE((
            SELECT SUM(CASE WHEN b.{{ cols.subscriptions.status }} IN ('late', 'failed') THEN 1 ELSE 0 END)
            FROM {{ tables.billing_transactions }} b
            WHERE b.workspace_id = :workspace_id
              AND b.{{ cols.customers.customer_id }} = a.{{ cols.customers.customer_id }}
              AND b.{{ cols.billing_transactions.txn_date }} <= :prediction_date
              AND b.{{ cols.billing_transactions.txn_date }} > date(:prediction_date, '-90 days')
        ), 0) AS late_txns_90d,
        COALESCE((
            SELECT SUM(u.{{ cols.plans.data_gb }})
            FROM {{ tables.usage_events }} u
            WHERE u.workspace_id = :workspace_id
              AND u.{{ cols.customers.customer_id }} = a.{{ cols.customers.customer_id }}
              AND u.{{ cols.usage_events.event_date }} <= :prediction_date
              AND u.{{ cols.usage_events.event_date }} > date(:prediction_date, '-30 days')
        ), 0) AS usage_30d
    FROM active a
    JOIN {{ tables.plans }} p
      ON p.workspace_id = :workspace_id
     AND p.{{ cols.plans.plan_code }} = a.{{ cols.plans.plan_code }}
)
SELECT
    CASE
        WHEN tickets_90d >= 3 OR late_txns_90d >= 2 OR usage_30d < 5 THEN 'Elevated behavioural risk'
        ELSE 'Standard'
    END AS risk_segment,
    COUNT(*) AS customers,
    ROUND(SUM({{ cols.plans.monthly_price }}), 2) AS mrr_ghs,
    ROUND(SUM(CASE WHEN churned_30d = 1 THEN {{ cols.plans.monthly_price }} ELSE 0 END), 2) AS churned_mrr_ghs,
    ROUND(100.0 * AVG(churned_30d), 2) AS churn_rate_pct
FROM signals
GROUP BY risk_segment
ORDER BY churn_rate_pct DESC;