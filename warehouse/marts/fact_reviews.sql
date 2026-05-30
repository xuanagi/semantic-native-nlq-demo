DROP TABLE IF EXISTS mart.fact_reviews;

CREATE TABLE mart.fact_reviews AS
WITH prepared AS (
    SELECT
        MD5(CONCAT_WS('||', COALESCE(user_id, ''), COALESCE(parent_asin, ''), COALESCE(timestamp_ms::TEXT, ''), COALESCE(title, ''), COALESCE(text, ''))) AS review_id,
        parent_asin AS product_id,
        asin,
        parent_asin,
        MD5(COALESCE(user_id, '')) AS user_id_hash,
        rating,
        title AS review_title,
        text AS review_text,
        review_ts,
        review_date,
        COALESCE(verified_purchase, FALSE) AS verified_purchase,
        COALESCE(helpful_vote, 0) AS helpful_votes,
        source_dataset
    FROM staging.raw_review_all_beauty
    WHERE parent_asin IS NOT NULL
      AND parent_asin <> ''
),
deduped AS (
    SELECT *,
        ROW_NUMBER() OVER (
            PARTITION BY review_id
            ORDER BY review_ts DESC NULLS LAST, helpful_votes DESC
        ) AS rn
    FROM prepared
)
SELECT
    review_id,
    product_id,
    asin,
    parent_asin,
    user_id_hash,
    rating,
    review_title,
    review_text,
    review_ts,
    review_date,
    verified_purchase,
    helpful_votes,
    source_dataset
FROM deduped
WHERE rn = 1;

CREATE UNIQUE INDEX IF NOT EXISTS fact_reviews_review_id_idx ON mart.fact_reviews (review_id);
CREATE INDEX IF NOT EXISTS fact_reviews_product_id_idx ON mart.fact_reviews (product_id);
CREATE INDEX IF NOT EXISTS fact_reviews_review_date_idx ON mart.fact_reviews (review_date);
