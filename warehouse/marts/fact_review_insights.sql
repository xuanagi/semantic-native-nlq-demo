CREATE TABLE IF NOT EXISTS mart.fact_review_insights (
    review_id TEXT NOT NULL,
    product_id TEXT NOT NULL,
    review_date DATE,
    sentiment_label TEXT NOT NULL,
    aspect TEXT,
    pain_point TEXT,
    evidence_span TEXT,
    is_high_helpful BOOLEAN NOT NULL DEFAULT FALSE,
    is_verified_purchase BOOLEAN NOT NULL DEFAULT FALSE,
    model_name TEXT NOT NULL,
    model_version TEXT NOT NULL,
    processed_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE UNIQUE INDEX IF NOT EXISTS fact_review_insights_review_model_idx
    ON mart.fact_review_insights (review_id, model_name, model_version);

CREATE INDEX IF NOT EXISTS fact_review_insights_product_id_idx
    ON mart.fact_review_insights (product_id);

CREATE INDEX IF NOT EXISTS fact_review_insights_review_date_idx
    ON mart.fact_review_insights (review_date);

CREATE INDEX IF NOT EXISTS fact_review_insights_sentiment_idx
    ON mart.fact_review_insights (sentiment_label);

CREATE INDEX IF NOT EXISTS fact_review_insights_aspect_idx
    ON mart.fact_review_insights (aspect);

CREATE INDEX IF NOT EXISTS fact_review_insights_pain_point_idx
    ON mart.fact_review_insights (pain_point);
