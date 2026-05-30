CREATE SCHEMA IF NOT EXISTS staging;
CREATE SCHEMA IF NOT EXISTS mart;

CREATE TABLE IF NOT EXISTS staging.raw_review_all_beauty (
    source_dataset TEXT NOT NULL,
    rating DOUBLE PRECISION,
    title TEXT,
    text TEXT,
    images_json TEXT,
    asin TEXT,
    parent_asin TEXT,
    user_id TEXT,
    timestamp_ms BIGINT,
    review_ts TIMESTAMPTZ,
    review_date DATE,
    helpful_vote INTEGER,
    verified_purchase BOOLEAN
);

CREATE TABLE IF NOT EXISTS staging.raw_meta_all_beauty (
    source_dataset TEXT NOT NULL,
    main_category TEXT,
    title TEXT,
    average_rating DOUBLE PRECISION,
    rating_number INTEGER,
    features_json TEXT,
    description_json TEXT,
    price TEXT,
    images_json TEXT,
    videos_json TEXT,
    store TEXT,
    categories_json TEXT,
    details_json TEXT,
    parent_asin TEXT,
    bought_together_json TEXT,
    subtitle TEXT,
    author TEXT
);

