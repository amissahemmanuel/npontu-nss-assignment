-- Monthly billed revenue panel with lagged, pre-outcome features.
-- One row per region/plan/feature month. :workspace_id, :prediction_date
WITH monthly_revenue AS (
    SELECT
        strftime('%Y-%m', b.{{ cols.billing_transactions.txn_date }}) AS feature_month,
        c.{{ cols.customers.region }},
        s.{{ cols.plans.plan_code }},
        SUM(CASE WHEN b.{{ cols.billing_transactions.amount }} > 0 THEN b.{{ cols.billing_transactions.amount }} ELSE 0 END) AS revenue
    FROM {{ tables.billing_transactions }} b
    JOIN {{ tables.customers }} c
      ON c.workspace_id = b.workspace_id
     AND c.{{ cols.customers.customer_id }} = b.{{ cols.customers.customer_id }}
    JOIN {{ tables.subscriptions }} s
      ON s.workspace_id = b.workspace_id
     AND s.{{ cols.customers.customer_id }} = b.{{ cols.customers.customer_id }}
     AND b.{{ cols.billing_transactions.txn_date }} >= s.{{ cols.subscriptions.start_date }}
     AND (s.{{ cols.subscriptions.end_date }} IS NULL OR b.{{ cols.billing_transactions.txn_date }} < s.{{ cols.subscriptions.end_date }})
    WHERE b.workspace_id = :workspace_id
      AND b.{{ cols.billing_transactions.txn_date }} <= :prediction_date
    GROUP BY strftime('%Y-%m', b.{{ cols.billing_transactions.txn_date }}), c.{{ cols.customers.region }}, s.{{ cols.plans.plan_code }}
),
windowed AS (
    SELECT
        feature_month,
        {{ cols.customers.region }},
        {{ cols.plans.plan_code }},
        CAST(strftime('%m', feature_month || '-01') AS INTEGER) AS month_of_year,
        revenue AS revenue_current,
        LAG(revenue, 1) OVER (
            PARTITION BY {{ cols.customers.region }}, {{ cols.plans.plan_code }} ORDER BY feature_month
        ) AS revenue_lag_1,
        LAG(revenue, 2) OVER (
            PARTITION BY {{ cols.customers.region }}, {{ cols.plans.plan_code }} ORDER BY feature_month
        ) AS revenue_lag_2,
        LAG(revenue, 3) OVER (
            PARTITION BY {{ cols.customers.region }}, {{ cols.plans.plan_code }} ORDER BY feature_month
        ) AS revenue_lag_3,
        LEAD(revenue, 1) OVER (
            PARTITION BY {{ cols.customers.region }}, {{ cols.plans.plan_code }} ORDER BY feature_month
        ) AS next_revenue,
        LEAD(feature_month, 1) OVER (
            PARTITION BY {{ cols.customers.region }}, {{ cols.plans.plan_code }} ORDER BY feature_month
        ) AS next_observed_month
    FROM monthly_revenue
),
aligned AS (
    SELECT
        feature_month,
        strftime('%Y-%m', date(feature_month || '-01', '+1 month')) AS target_month,
        {{ cols.customers.region }},
        {{ cols.plans.plan_code }},
        month_of_year,
        revenue_current,
        revenue_lag_1,
        revenue_lag_2,
        revenue_lag_3,
        CASE
            WHEN next_observed_month = strftime('%Y-%m', date(feature_month || '-01', '+1 month'))
            THEN next_revenue
            ELSE NULL
        END AS revenue_next_month
    FROM windowed
)
SELECT *
FROM aligned
WHERE revenue_lag_1 IS NOT NULL
ORDER BY feature_month, {{ cols.customers.region }}, {{ cols.plans.plan_code }};
