DROP TABLE IF EXISTS mart.fact_opportunity_scores;

CREATE TABLE mart.fact_opportunity_scores AS
WITH insight_daily AS (
    SELECT
        product_id,
        review_date AS date,
        SUM(CASE WHEN sentiment_label = 'negative' THEN 1 ELSE 0 END)::INTEGER AS negative_insight_count,
        SUM(CASE WHEN sentiment_label = 'negative' AND is_high_helpful THEN 1 ELSE 0 END)::INTEGER AS high_helpful_negative_insight_count
    FROM mart.fact_review_insights
    GROUP BY product_id, review_date
),
base AS (
    SELECT
        pdm.product_id,
        dp.category,
        pdm.date,
        dp.price_band,
        COALESCE(dp.rating_number, 0)::INTEGER AS rating_number,
        COALESCE(pdm.review_velocity_30d, 0)::NUMERIC(10, 4) AS review_velocity_30d,
        COALESCE(pdm.avg_rating, 0)::NUMERIC(10, 4) AS avg_rating,
        COALESCE(pdm.negative_review_rate, 0)::NUMERIC(10, 4) AS negative_review_rate,
        COALESCE(
            SUM(COALESCE(id.negative_insight_count, 0)) OVER (
                PARTITION BY pdm.product_id
                ORDER BY pdm.date
                ROWS BETWEEN 89 PRECEDING AND CURRENT ROW
            ),
            0
        )::INTEGER AS negative_insight_90d,
        COALESCE(
            SUM(COALESCE(id.high_helpful_negative_insight_count, 0)) OVER (
                PARTITION BY pdm.product_id
                ORDER BY pdm.date
                ROWS BETWEEN 89 PRECEDING AND CURRENT ROW
            ),
            0
        )::INTEGER AS high_helpful_negative_insight_90d
    FROM mart.fact_product_daily_metrics AS pdm
    JOIN mart.dim_products AS dp
      ON dp.product_id = pdm.product_id
    LEFT JOIN insight_daily AS id
      ON id.product_id = pdm.product_id
     AND id.date = pdm.date
),
components AS (
    SELECT
        product_id,
        category,
        date,
        price_band,
        rating_number,
        review_velocity_30d,
        avg_rating,
        negative_review_rate,
        negative_insight_90d,
        high_helpful_negative_insight_90d,
        (LEAST(review_velocity_30d, 30) * 2.0)::NUMERIC(10, 4) AS demand_score,
        (
            LEAST(negative_insight_90d, 20) * 1.2
            + LEAST(high_helpful_negative_insight_90d, 10) * 2.5
        )::NUMERIC(10, 4) AS pain_score,
        (
            CASE price_band
                WHEN '<10' THEN 3
                WHEN '10-20' THEN 5
                WHEN '20-40' THEN 7
                WHEN '40-80' THEN 4
                WHEN '80+' THEN 2
                ELSE 0
            END
        )::NUMERIC(10, 4) AS price_opportunity_score,
        (
            GREATEST(4.2 - avg_rating, 0) * 15
            + LEAST(high_helpful_negative_insight_90d, 10) * 1.5
        )::NUMERIC(10, 4) AS content_opportunity_score,
        (LEAST(rating_number, 500) / 50.0)::NUMERIC(10, 4) AS competition_score
    FROM base
)
SELECT
    product_id,
    category,
    date,
    demand_score,
    pain_score,
    competition_score,
    price_opportunity_score,
    content_opportunity_score,
    (
        demand_score
        + pain_score
        + price_opportunity_score
        + content_opportunity_score
        - competition_score
    )::NUMERIC(10, 4) AS overall_opportunity_score,
    negative_insight_90d,
    high_helpful_negative_insight_90d,
    rating_number AS competition_proxy_rating_number,
    COALESCE(
        NULLIF(
            CONCAT_WS(
                '；',
                CASE WHEN review_velocity_30d >= 15 THEN '需求增长明显' END,
                CASE WHEN negative_insight_90d >= 6 THEN '负向痛点集中' END,
                CASE WHEN avg_rating <= 4.0 THEN '评分存在改进空间' END,
                CASE WHEN high_helpful_negative_insight_90d >= 3 THEN '高帮助度差评提供了可验证证据' END,
                CASE WHEN price_band IN ('10-20', '20-40') THEN '主流价格带仍有切入空间' END,
                CASE WHEN rating_number >= 400 THEN '竞争较强，需要谨慎验证' END
            ),
            ''
        ),
        '暂无显著机会理由'
    ) AS reason
FROM components;

CREATE INDEX IF NOT EXISTS fact_opportunity_scores_product_id_idx ON mart.fact_opportunity_scores (product_id);
CREATE INDEX IF NOT EXISTS fact_opportunity_scores_date_idx ON mart.fact_opportunity_scores (date);
