DROP TABLE IF EXISTS mart.dim_products;

CREATE TABLE mart.dim_products AS
WITH deduped_meta AS (
    SELECT
        parent_asin,
        main_category,
        title,
        average_rating,
        rating_number,
        features_json,
        description_json,
        price,
        images_json,
        store,
        categories_json,
        details_json,
        ROW_NUMBER() OVER (PARTITION BY parent_asin ORDER BY rating_number DESC NULLS LAST, average_rating DESC NULLS LAST) AS rn
    FROM staging.raw_meta_all_beauty
    WHERE parent_asin IS NOT NULL
      AND parent_asin <> ''
)
SELECT
    parent_asin AS product_id,
    parent_asin AS asin,
    parent_asin,
    COALESCE(NULLIF(title, ''), parent_asin) AS title,
    NULLIF(store, '') AS brand,
    COALESCE(NULLIF(main_category, ''), 'All Beauty') AS category,
    COALESCE(NULLIF(main_category, ''), 'All Beauty') AS main_category,
    CASE
        WHEN price ~ '[0-9]' THEN REGEXP_REPLACE(price, '[^0-9.]', '', 'g')::NUMERIC
        ELSE NULL
    END AS price,
    CASE
        WHEN price IS NULL OR price = '' THEN 'unknown'
        WHEN REGEXP_REPLACE(price, '[^0-9.]', '', 'g') = '' THEN 'unknown'
        WHEN REGEXP_REPLACE(price, '[^0-9.]', '', 'g')::NUMERIC < 10 THEN '<10'
        WHEN REGEXP_REPLACE(price, '[^0-9.]', '', 'g')::NUMERIC < 20 THEN '10-20'
        WHEN REGEXP_REPLACE(price, '[^0-9.]', '', 'g')::NUMERIC < 40 THEN '20-40'
        WHEN REGEXP_REPLACE(price, '[^0-9.]', '', 'g')::NUMERIC < 80 THEN '40-80'
        ELSE '80+'
    END AS price_band,
    description_json AS description,
    features_json AS features,
    NULL::TEXT AS image_url,
    average_rating,
    rating_number,
    categories_json,
    details_json
FROM deduped_meta
WHERE rn = 1;

CREATE UNIQUE INDEX IF NOT EXISTS dim_products_product_id_idx ON mart.dim_products (product_id);
CREATE INDEX IF NOT EXISTS dim_products_category_idx ON mart.dim_products (category);
CREATE INDEX IF NOT EXISTS dim_products_price_band_idx ON mart.dim_products (price_band);

