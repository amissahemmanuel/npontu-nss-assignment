-- Business Q: How do late payments and ticket volume relate to churn?
-- Techniques: CTEs, joins, aggregation, subquery
-- :workspace_id, :prediction_date

WITH active AS (
    SELECT
        s.{{ cols.customers.customer_id }},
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
late_stats AS (
    SELECT
        {{ cols.customers.customer_id }},
        SUM(CASE WHEN {{ cols.subscriptions.status }} IN ('late', 'failed') THEN 1 ELSE 0 END) AS late_or_failed_txns,
        AVG({{ cols.billing_transactions.days_late }}) AS avg_days_late
    FROM {{ tables.billing_transactions }}
    WHERE workspace_id = :workspace_id
      AND {{ cols.billing_transactions.txn_date }} <= :prediction_date
    GROUP BY {{ cols.customers.customer_id }}
),
ticket_stats AS (
    SELECT
        {{ cols.customers.customer_id }},
        COUNT(*) AS ticket_count,
        SUM(CASE WHEN {{ cols.support_tickets.severity }} IN ('high', 'critical') THEN 1 ELSE 0 END) AS severe_tickets
    FROM {{ tables.support_tickets }}
    WHERE workspace_id = :workspace_id
      AND {{ cols.support_tickets.opened_at }} <= :prediction_date
    GROUP BY {{ cols.customers.customer_id }}
)
SELECT
    CASE
        WHEN COALESCE(l.late_or_failed_txns, 0) = 0 THEN '0 late'
        WHEN l.late_or_failed_txns BETWEEN 1 AND 2 THEN '1-2 late'
        ELSE '3+ late'
    END AS late_payment_band,
    CASE
        WHEN COALESCE(t.ticket_count, 0) = 0 THEN '0 tickets'
        WHEN t.ticket_count BETWEEN 1 AND 2 THEN '1-2 tickets'
        ELSE '3+ tickets'
    END AS ticket_band,
    COUNT(*) AS customers,
    SUM(a.churned_30d) AS churned,
    ROUND(100.0 * AVG(a.churned_30d), 2) AS churn_rate_pct,
    ROUND(AVG(COALESCE(l.avg_days_late, 0)), 2) AS avg_days_late,
    ROUND(AVG(COALESCE(t.severe_tickets, 0)), 2) AS avg_severe_tickets
FROM active a
LEFT JOIN late_stats l ON l.{{ cols.customers.customer_id }} = a.{{ cols.customers.customer_id }}
LEFT JOIN ticket_stats t ON t.{{ cols.customers.customer_id }} = a.{{ cols.customers.customer_id }}
GROUP BY late_payment_band, ticket_band
ORDER BY churn_rate_pct DESC;