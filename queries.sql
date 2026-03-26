-- =============================================================================
-- sql/queries.sql
-- Optimized analytical queries for the data warehouse.
-- Compatible with DuckDB (local), PostgreSQL, BigQuery, and Snowflake.
-- All queries use CTEs for readability and are index/partition-aware.
-- =============================================================================


-- =============================================================================
-- 1. MONTHLY REVENUE SUMMARY WITH MoM GROWTH
-- Partitioned by year to leverage date-based partitioning on large tables.
-- =============================================================================

WITH monthly_revenue AS (
    SELECT
        DATE_TRUNC('month', timestamp)   AS month,
        COUNT(*)                          AS total_orders,
        COUNT(DISTINCT customer_id)       AS unique_customers,
        SUM(net_revenue)                  AS revenue,
        SUM(gmv)                          AS gross_gmv,
        AVG(net_revenue)                  AS avg_order_value,
        SUM(discount_amount)              AS total_discounts,
        SUM(CASE WHEN status = 'completed'  THEN 1 ELSE 0 END) AS completed_orders,
        SUM(CASE WHEN status = 'cancelled'  THEN 1 ELSE 0 END) AS cancelled_orders,
        SUM(CASE WHEN status = 'refunded'   THEN 1 ELSE 0 END) AS refunded_orders
    FROM transactions
    WHERE timestamp >= '2022-01-01'
      AND timestamp <  CURRENT_DATE
    GROUP BY 1
),
growth AS (
    SELECT
        month,
        revenue,
        total_orders,
        unique_customers,
        avg_order_value,
        total_discounts,
        completed_orders,
        cancelled_orders,
        refunded_orders,
        LAG(revenue)       OVER (ORDER BY month) AS prev_revenue,
        LAG(total_orders)  OVER (ORDER BY month) AS prev_orders,
        SUM(revenue)       OVER (ORDER BY month ROWS UNBOUNDED PRECEDING) AS cumulative_revenue,
        ROUND(100.0 * completed_orders / NULLIF(total_orders, 0), 2)  AS completion_rate_pct,
        ROUND(100.0 * cancelled_orders / NULLIF(total_orders, 0), 2)  AS cancellation_rate_pct
    FROM monthly_revenue
)
SELECT
    month,
    revenue,
    ROUND(100.0 * (revenue - prev_revenue) / NULLIF(prev_revenue, 0), 2) AS mom_growth_pct,
    total_orders,
    ROUND(100.0 * (total_orders - prev_orders) / NULLIF(prev_orders, 0), 2) AS orders_growth_pct,
    unique_customers,
    ROUND(avg_order_value, 2)    AS avg_order_value,
    total_discounts,
    cumulative_revenue,
    completion_rate_pct,
    cancellation_rate_pct
FROM growth
ORDER BY month DESC;


-- =============================================================================
-- 2. CATEGORY PERFORMANCE DASHBOARD
-- Revenue share, conversion rates, and discount impact per category.
-- Uses window functions to avoid subquery re-scans.
-- =============================================================================

WITH category_stats AS (
    SELECT
        category,
        COUNT(*)                                        AS total_orders,
        COUNT(DISTINCT customer_id)                     AS unique_customers,
        SUM(net_revenue)                                AS revenue,
        SUM(gmv)                                        AS gmv,
        AVG(net_revenue)                                AS avg_ticket,
        AVG(discount_pct)                               AS avg_discount_pct,
        SUM(CASE WHEN status = 'completed' THEN 1 END)  AS completed,
        SUM(CASE WHEN is_first_purchase = TRUE THEN 1 END) AS new_customer_orders
    FROM transactions
    WHERE status IN ('completed', 'cancelled', 'refunded')
    GROUP BY category
),
enriched AS (
    SELECT
        category,
        revenue,
        gmv,
        total_orders,
        unique_customers,
        ROUND(avg_ticket, 2)                          AS avg_ticket,
        ROUND(100.0 * avg_discount_pct, 2)            AS avg_discount_pct,
        ROUND(100.0 * completed / NULLIF(total_orders, 0), 2) AS conversion_rate_pct,
        ROUND(100.0 * revenue / SUM(revenue) OVER (), 2)      AS revenue_share_pct,
        ROUND(100.0 * total_orders / SUM(total_orders) OVER (), 2) AS orders_share_pct,
        ROUND(gmv - revenue, 2)                       AS total_discount_given,
        RANK() OVER (ORDER BY revenue DESC)           AS revenue_rank
    FROM category_stats
)
SELECT *
FROM enriched
ORDER BY revenue_rank;


-- =============================================================================
-- 3. CUSTOMER RFM SEGMENTATION (Recency, Frequency, Monetary)
-- Scores each customer 1-5 on R, F, M using NTILE.
-- Used for targeted marketing campaigns.
-- =============================================================================

WITH customer_base AS (
    SELECT
        customer_id,
        MAX(timestamp)                          AS last_purchase_date,
        COUNT(DISTINCT transaction_id)          AS frequency,
        SUM(net_revenue)                        AS monetary,
        DATEDIFF('day', MAX(timestamp), CURRENT_DATE) AS recency_days
    FROM transactions
    WHERE status = 'completed'
    GROUP BY customer_id
),
rfm_scores AS (
    SELECT
        customer_id,
        recency_days,
        frequency,
        ROUND(monetary, 2)                           AS monetary,
        NTILE(5) OVER (ORDER BY recency_days DESC)   AS r_score,   -- lower recency = better
        NTILE(5) OVER (ORDER BY frequency ASC)       AS f_score,
        NTILE(5) OVER (ORDER BY monetary ASC)        AS m_score
    FROM customer_base
),
rfm_segments AS (
    SELECT
        customer_id,
        recency_days,
        frequency,
        monetary,
        r_score,
        f_score,
        m_score,
        CONCAT(r_score::TEXT, f_score::TEXT, m_score::TEXT)  AS rfm_code,
        ROUND((r_score + f_score + m_score) / 3.0, 2)        AS rfm_avg,
        CASE
            WHEN r_score >= 4 AND f_score >= 4 AND m_score >= 4 THEN 'Champions'
            WHEN r_score >= 3 AND f_score >= 3                   THEN 'Loyal Customers'
            WHEN r_score >= 4 AND f_score <= 2                   THEN 'New Customers'
            WHEN r_score >= 3 AND m_score >= 4                   THEN 'Potential Loyalists'
            WHEN r_score <= 2 AND f_score >= 3                   THEN 'At Risk'
            WHEN r_score <= 2 AND f_score >= 4 AND m_score >= 4  THEN 'Cant Lose Them'
            WHEN r_score <= 1 AND f_score <= 1                   THEN 'Lost'
            ELSE 'Needs Attention'
        END AS segment
    FROM rfm_scores
)
SELECT * FROM rfm_segments
ORDER BY rfm_avg DESC;


-- =============================================================================
-- 4. HOURLY ORDER HEATMAP
-- Traffic pattern analysis for infrastructure scaling decisions.
-- =============================================================================

SELECT
    EXTRACT(DOW  FROM timestamp)  AS day_of_week,   -- 0=Sun, 6=Sat
    EXTRACT(HOUR FROM timestamp)  AS hour_of_day,
    COUNT(*)                       AS total_orders,
    ROUND(SUM(net_revenue), 2)     AS revenue,
    ROUND(AVG(net_revenue), 2)     AS avg_ticket,
    ROUND(100.0 * SUM(CASE WHEN status = 'completed' THEN 1 ELSE 0 END) / COUNT(*), 2) AS completion_rate
FROM transactions
GROUP BY 1, 2
ORDER BY 1, 2;


-- =============================================================================
-- 5. COHORT RETENTION ANALYSIS (Monthly)
-- Identifies customer retention across acquisition cohorts.
-- =============================================================================

WITH first_orders AS (
    SELECT
        customer_id,
        DATE_TRUNC('month', MIN(timestamp)) AS cohort_month
    FROM transactions
    WHERE status = 'completed'
    GROUP BY customer_id
),
customer_activity AS (
    SELECT
        t.customer_id,
        fo.cohort_month,
        DATE_TRUNC('month', t.timestamp)                 AS activity_month,
        DATEDIFF('month', fo.cohort_month, DATE_TRUNC('month', t.timestamp)) AS periods_since_cohort
    FROM transactions t
    JOIN first_orders fo USING (customer_id)
    WHERE t.status = 'completed'
),
cohort_sizes AS (
    SELECT cohort_month, COUNT(DISTINCT customer_id) AS cohort_size
    FROM first_orders
    GROUP BY cohort_month
),
retention_data AS (
    SELECT
        ca.cohort_month,
        ca.periods_since_cohort,
        COUNT(DISTINCT ca.customer_id) AS retained_customers
    FROM customer_activity ca
    GROUP BY 1, 2
)
SELECT
    rd.cohort_month,
    cs.cohort_size,
    rd.periods_since_cohort,
    rd.retained_customers,
    ROUND(100.0 * rd.retained_customers / cs.cohort_size, 2) AS retention_rate_pct
FROM retention_data rd
JOIN cohort_sizes cs USING (cohort_month)
ORDER BY cohort_month, periods_since_cohort;


-- =============================================================================
-- 6. REGION × CHANNEL CROSS ANALYSIS
-- Identifies which acquisition channels perform best per region.
-- =============================================================================

SELECT
    region,
    channel,
    COUNT(*)                          AS orders,
    COUNT(DISTINCT customer_id)       AS customers,
    ROUND(SUM(net_revenue), 2)        AS revenue,
    ROUND(AVG(net_revenue), 2)        AS avg_ticket,
    ROUND(AVG(discount_pct) * 100, 2) AS avg_discount_pct,
    ROUND(100.0 * SUM(CASE WHEN status = 'completed' THEN 1 ELSE 0 END) / COUNT(*), 2) AS completion_rate,
    RANK() OVER (
        PARTITION BY region
        ORDER BY SUM(net_revenue) DESC
    ) AS channel_rank_in_region
FROM transactions
GROUP BY region, channel
ORDER BY region, revenue DESC;


-- =============================================================================
-- 7. DISCOUNT IMPACT ANALYSIS
-- Measures revenue leakage and volume uplift from discounting strategy.
-- =============================================================================

WITH discount_buckets AS (
    SELECT
        CASE
            WHEN discount_pct = 0            THEN 'No Discount'
            WHEN discount_pct <= 0.10        THEN '1–10%'
            WHEN discount_pct <= 0.20        THEN '11–20%'
            ELSE '21%+'
        END                                  AS discount_bucket,
        status,
        net_revenue,
        gmv,
        discount_amount,
        customer_segment
    FROM transactions
)
SELECT
    discount_bucket,
    COUNT(*)                                AS orders,
    ROUND(SUM(net_revenue), 2)              AS total_revenue,
    ROUND(SUM(discount_amount), 2)          AS total_discounts,
    ROUND(AVG(net_revenue), 2)              AS avg_ticket,
    ROUND(100.0 * SUM(CASE WHEN status = 'completed' THEN 1 ELSE 0 END) / COUNT(*), 2) AS conversion_rate
FROM discount_buckets
GROUP BY discount_bucket
ORDER BY CASE discount_bucket
    WHEN 'No Discount' THEN 1
    WHEN '1–10%'       THEN 2
    WHEN '11–20%'      THEN 3
    ELSE 4
END;
