DROP TABLE IF EXISTS mart.fact_product_daily_metrics;

CREATE TABLE mart.fact_product_daily_metrics AS
WITH daily AS (
    SELECT
        product_id,
        review_date AS date,
        COUNT(*)::INTEGER AS review_count,
        AVG(rating)::NUMERIC(10, 4) AS avg_rating,
        SUM(CASE WHEN rating <= 2 THEN 1 ELSE 0 END)::INTEGER AS negative_review_count,
        (SUM(CASE WHEN rating <= 2 THEN 1 ELSE 0 END)::NUMERIC / NULLIF(COUNT(*), 0))::NUMERIC(10, 4) AS negative_review_rate
    FROM mart.fact_reviews
    GROUP BY product_id, review_date
)
SELECT
    product_id,
    date,
    review_count,
    avg_rating,
    negative_review_count,
    negative_review_rate,
    SUM(review_count) OVER (
        PARTITION BY product_id
        ORDER BY date
        ROWS BETWEEN 6 PRECEDING AND CURRENT ROW
    )::INTEGER AS review_velocity_7d,
    SUM(review_count) OVER (
        PARTITION BY product_id
        ORDER BY date
        ROWS BETWEEN 29 PRECEDING AND CURRENT ROW
    )::INTEGER AS review_velocity_30d,
    (avg_rating - LAG(avg_rating, 30) OVER (PARTITION BY product_id ORDER BY date))::NUMERIC(10, 4) AS rating_change_30d,
    (negative_review_rate - LAG(negative_review_rate, 30) OVER (PARTITION BY product_id ORDER BY date))::NUMERIC(10, 4) AS negative_rate_change_30d
FROM daily;

CREATE INDEX IF NOT EXISTS fact_product_daily_metrics_product_id_idx ON mart.fact_product_daily_metrics (product_id);
CREATE INDEX IF NOT EXISTS fact_product_daily_metrics_date_idx ON mart.fact_product_daily_metrics (date);

