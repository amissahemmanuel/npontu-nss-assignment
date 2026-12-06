-- Business Q: How does recent usage intensity relate to churn?
-- Techniques: window functions (NTILE, LAG via monthly trend CTE), CTEs
-- :workspace_id, :prediction_date

WITH monthly_usage AS (
    SELECT
        {{ cols.customers.customer_id }},
        strftime('%Y-%m', {{ cols.usage_events.event_date }}) AS usage_month,
        SUM({{ cols.plans.data_gb }}) AS monthly_data_gb
    FROM {{ tables.usage_events }}
    WHERE workspace_id = :workspace_id
      AND {{ cols.usage_events.event_date }} <= :prediction_date
      AND {{ cols.usage_events.event_date }} > date(:prediction_date, '-90 days')
    GROUP BY {{ cols.customers.customer_id }}, strftime('%Y-%m', {{ cols.usage_events.event_date }})
),
usage_trend AS (
    SELECT
        {{ cols.customers.customer_id }},
        usage_month,
        monthly_data_gb,
        LAG(monthly_data_gb) OVER (
            PARTITION BY {{ cols.customers.customer_id }}
            ORDER BY usage_month
        ) AS prev_month_gb
    FROM monthly_usage
),
customer_usage AS (
    SELECT
        {{ cols.customers.customer_id }},
        SUM(monthly_data_gb) AS data_90d,
        AVG(
            CASE
                WHEN prev_month_gb IS NULL OR prev_month_gb = 0 THEN NULL
                ELSE (monthly_data_gb - prev_month_gb) * 1.0 / prev_month_gb
            END
        ) AS avg_mom_change
    FROM usage_trend
    GROUP BY {{ cols.customers.customer_id }}
),
active AS (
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
scored AS (
    SELECT
        a.{{ cols.customers.customer_id }},
        a.churned_30d,
        COALESCE(u.data_90d, 0) AS data_90d,
        u.avg_mom_change,
        NTILE(10) OVER (ORDER BY COALESCE(u.data_90d, 0)) AS usage_decile
    FROM active a
    LEFT JOIN customer_usage u ON u.{{ cols.customers.customer_id }} = a.{{ cols.customers.customer_id }}
)
SELECT
    usage_decile,
    COUNT(*) AS customers,
    ROUND(AVG(data_90d), 2) AS avg_data_90d,
    ROUND(AVG(avg_mom_change), 3) AS avg_mom_change,
    SUM(churned_30d) AS churned,
    ROUND(100.0 * AVG(churned_30d), 2) AS churn_rate_pct
FROM scored
GROUP BY usage_decile
ORDER BY usage_decile;