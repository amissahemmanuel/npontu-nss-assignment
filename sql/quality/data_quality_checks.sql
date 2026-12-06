-- Data quality pack for tenant-scoped business tables
-- Parameters: :workspace_id, :prediction_date

-- Q1: Missing key contact fields
SELECT
    'missing_contact' AS check_id,
    'Missing email or phone on customers' AS check_name,
    COUNT(*) AS issue_count
FROM {{ tables.customers }}
WHERE workspace_id = :workspace_id
  AND ({{ cols.customers.email }} IS NULL OR TRIM({{ cols.customers.email }}) = '' OR {{ cols.customers.phone }} IS NULL OR TRIM({{ cols.customers.phone }}) = '');

-- Q2: Duplicate emails across customer_ids
SELECT
    'duplicate_emails' AS check_id,
    'Same email used by multiple customer_ids' AS check_name,
    COUNT(*) AS issue_count
FROM (
    SELECT {{ cols.customers.email }}
    FROM {{ tables.customers }}
    WHERE workspace_id = :workspace_id
      AND {{ cols.customers.email }} IS NOT NULL
    GROUP BY {{ cols.customers.email }}
    HAVING COUNT(DISTINCT {{ cols.customers.customer_id }}) > 1
);

-- Q3: Inconsistent region label casing (all-uppercase injected labels)
SELECT
    'inconsistent_region_labels' AS check_id,
    'Region labels with inconsistent casing' AS check_name,
    COUNT(*) AS issue_count
FROM {{ tables.customers }}
WHERE workspace_id = :workspace_id
  AND {{ cols.customers.region }} = UPPER({{ cols.customers.region }})
  AND {{ cols.customers.region }} GLOB '*[A-Z]*'
  AND {{ cols.customers.region }} NOT GLOB '*[a-z]*';

-- Q4: Inconsistent / invalid gender labels
SELECT
    'inconsistent_gender' AS check_id,
    'Unexpected gender labels' AS check_name,
    COUNT(*) AS issue_count
FROM {{ tables.customers }}
WHERE workspace_id = :workspace_id
  AND {{ cols.customers.gender }} IS NOT NULL
  AND {{ cols.customers.gender }} NOT IN ('F', 'M', 'Other');

-- Q5: Impossible / future signup dates
SELECT
    'impossible_signup_dates' AS check_id,
    'Signup dates after prediction horizon' AS check_name,
    COUNT(*) AS issue_count
FROM {{ tables.customers }}
WHERE workspace_id = :workspace_id
  AND {{ cols.customers.signup_date }} > :prediction_date;

-- Q6: Negative or zero billing amounts
SELECT
    'anomalous_billing_amounts' AS check_id,
    'Billing amounts <= 0' AS check_name,
    COUNT(*) AS issue_count
FROM {{ tables.billing_transactions }}
WHERE workspace_id = :workspace_id
  AND {{ cols.billing_transactions.amount }} <= 0;

-- Q7: Usage outliers (very high weekly data)
SELECT
    'usage_outliers' AS check_id,
    'Weekly data_gb above 5000' AS check_name,
    COUNT(*) AS issue_count
FROM {{ tables.usage_events }}
WHERE workspace_id = :workspace_id
  AND {{ cols.plans.data_gb }} > 5000;

-- Q8: Missing age_band
SELECT
    'missing_age_band' AS check_id,
    'Customers with null age_band' AS check_name,
    COUNT(*) AS issue_count
FROM {{ tables.customers }}
WHERE workspace_id = :workspace_id
  AND {{ cols.customers.age_band }} IS NULL;
