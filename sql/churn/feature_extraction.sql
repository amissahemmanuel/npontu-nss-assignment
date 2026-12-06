-- Feature extraction: one row per active customer at prediction_date
-- All features are restricted to data on or before :prediction_date (leakage control)
-- Target churned_30d uses post-prediction end_date only for labelling
-- :workspace_id, :prediction_date

WITH active_customers AS (
    SELECT
        s.workspace_id,
        s.{{ cols.customers.customer_id }},
        s.{{ cols.plans.plan_code }},
        s.{{ cols.subscriptions.auto_renew }},
        s.{{ cols.subscriptions.start_date }},
        s.{{ cols.subscriptions.end_date }},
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
usage_feats AS (
    SELECT
        {{ cols.customers.customer_id }},
        SUM(CASE WHEN {{ cols.usage_events.event_date }} > date(:prediction_date, '-30 days') THEN {{ cols.plans.data_gb }} ELSE 0 END) AS usage_gb_30d,
        SUM(CASE WHEN {{ cols.usage_events.event_date }} > date(:prediction_date, '-90 days') THEN {{ cols.plans.data_gb }} ELSE 0 END) AS usage_gb_90d,
        AVG(CASE WHEN {{ cols.usage_events.event_date }} > date(:prediction_date, '-30 days') THEN {{ cols.usage_events.voice_minutes }} END) AS avg_voice_30d,
        COUNT(CASE WHEN {{ cols.usage_events.event_date }} > date(:prediction_date, '-30 days') THEN 1 END) AS usage_events_30d
    FROM {{ tables.usage_events }}
    WHERE workspace_id = :workspace_id
      AND {{ cols.usage_events.event_date }} <= :prediction_date
    GROUP BY {{ cols.customers.customer_id }}
),
billing_feats AS (
    SELECT
        {{ cols.customers.customer_id }},
        SUM(CASE WHEN {{ cols.subscriptions.status }} IN ('late', 'failed') AND {{ cols.billing_transactions.txn_date }} > date(:prediction_date, '-90 days') THEN 1 ELSE 0 END) AS late_txns_90d,
        AVG(CASE WHEN {{ cols.billing_transactions.txn_date }} > date(:prediction_date, '-90 days') THEN {{ cols.billing_transactions.days_late }} END) AS avg_days_late_90d,
        SUM(CASE WHEN {{ cols.billing_transactions.txn_date }} > date(:prediction_date, '-90 days') THEN {{ cols.billing_transactions.amount }} ELSE 0 END) AS billed_amount_90d,
        SUM(CASE WHEN {{ cols.subscriptions.status }} = 'failed' AND {{ cols.billing_transactions.txn_date }} > date(:prediction_date, '-90 days') THEN 1 ELSE 0 END) AS failed_txns_90d
    FROM {{ tables.billing_transactions }}
    WHERE workspace_id = :workspace_id
      AND {{ cols.billing_transactions.txn_date }} <= :prediction_date
    GROUP BY {{ cols.customers.customer_id }}
),
ticket_feats AS (
    SELECT
        {{ cols.customers.customer_id }},
        COUNT(CASE WHEN {{ cols.support_tickets.opened_at }} > date(:prediction_date, '-90 days') THEN 1 END) AS tickets_90d,
        SUM(CASE WHEN {{ cols.support_tickets.severity }} IN ('high', 'critical') AND {{ cols.support_tickets.opened_at }} > date(:prediction_date, '-90 days') THEN 1 ELSE 0 END) AS severe_tickets_90d,
        SUM(CASE WHEN {{ cols.subscriptions.status }} = 'open' THEN 1 ELSE 0 END) AS open_tickets
    FROM {{ tables.support_tickets }}
    WHERE workspace_id = :workspace_id
      AND {{ cols.support_tickets.opened_at }} <= :prediction_date
    GROUP BY {{ cols.customers.customer_id }}
)
SELECT
    a.{{ cols.customers.customer_id }},
    a.{{ cols.plans.plan_code }},
    a.{{ cols.subscriptions.auto_renew }},
    c.{{ cols.customers.region }},
    c.{{ cols.customers.age_band }},
    CAST(julianday(:prediction_date) - julianday(c.{{ cols.customers.signup_date }}) AS INTEGER) AS tenure_days,
    p.{{ cols.plans.monthly_price }},
    p.{{ cols.plans.data_gb }} AS plan_data_gb,
    p.{{ cols.plans.contract_months }},
    COALESCE(u.usage_gb_30d, 0) AS usage_gb_30d,
    COALESCE(u.usage_gb_90d, 0) AS usage_gb_90d,
    COALESCE(u.avg_voice_30d, 0) AS avg_voice_30d,
    COALESCE(u.usage_events_30d, 0) AS usage_events_30d,
    CASE WHEN p.{{ cols.plans.data_gb }} > 0 THEN COALESCE(u.usage_gb_30d, 0) * 1.0 / p.{{ cols.plans.data_gb }} ELSE 0 END AS usage_ratio_30d,
    COALESCE(b.late_txns_90d, 0) AS late_txns_90d,
    COALESCE(b.avg_days_late_90d, 0) AS avg_days_late_90d,
    COALESCE(b.billed_amount_90d, 0) AS billed_amount_90d,
    COALESCE(b.failed_txns_90d, 0) AS failed_txns_90d,
    COALESCE(t.tickets_90d, 0) AS tickets_90d,
    COALESCE(t.severe_tickets_90d, 0) AS severe_tickets_90d,
    COALESCE(t.open_tickets, 0) AS open_tickets,
    a.churned_30d
FROM active_customers a
JOIN {{ tables.customers }} c
  ON c.workspace_id = a.workspace_id
 AND c.{{ cols.customers.customer_id }} = a.{{ cols.customers.customer_id }}
JOIN {{ tables.plans }} p
  ON p.workspace_id = a.workspace_id
 AND p.{{ cols.plans.plan_code }} = a.{{ cols.plans.plan_code }}
LEFT JOIN usage_feats u ON u.{{ cols.customers.customer_id }} = a.{{ cols.customers.customer_id }}
LEFT JOIN billing_feats b ON b.{{ cols.customers.customer_id }} = a.{{ cols.customers.customer_id }}
LEFT JOIN ticket_feats t ON t.{{ cols.customers.customer_id }} = a.{{ cols.customers.customer_id }};
