-- Business Q: Which region/product combinations contribute most revenue?
-- Techniques: joins, filtering, grouping and aggregation, subquery.
-- :workspace_id, :prediction_date
WITH segment_revenue AS (
    SELECT
        c.{{ cols.customers.region }},
        s.{{ cols.plans.plan_code }},
        COUNT(DISTINCT b.{{ cols.customers.customer_id }}) AS paying_customers,
        SUM(CASE WHEN b.{{ cols.billing_transactions.amount }} > 0 THEN b.{{ cols.billing_transactions.amount }} ELSE 0 END) AS revenue_ghs
    FROM {{ tables.billing_transactions }} b
    JOIN {{ tables.customers }} c
      ON c.workspace_id = b.workspace_id
     AND c.{{ cols.customers.customer_id }} = b.{{ cols.customers.customer_id }}
    JOIN {{ tables.subscriptions }} s
      ON s.workspace_id = b.workspace_id
     AND s.{{ cols.customers.customer_id }} = b.{{ cols.customers.customer_id }}
    WHERE b.workspace_id = :workspace_id
      AND b.{{ cols.billing_transactions.txn_date }} <= :prediction_date
    GROUP BY c.{{ cols.customers.region }}, s.{{ cols.plans.plan_code }}
)
SELECT
    {{ cols.customers.region }},
    {{ cols.plans.plan_code }},
    paying_customers,
    ROUND(revenue_ghs, 2) AS revenue_ghs,
    ROUND(100.0 * revenue_ghs / NULLIF((SELECT SUM(revenue_ghs) FROM segment_revenue), 0), 2)
        AS revenue_share_pct
FROM segment_revenue
ORDER BY revenue_ghs DESC;
