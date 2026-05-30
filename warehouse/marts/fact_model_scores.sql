DROP TABLE IF EXISTS mart.fact_model_scores;

CREATE TABLE mart.fact_model_scores (
    product_id TEXT NOT NULL,
    category TEXT NOT NULL,
    anchor_date DATE NOT NULL,
    model_name TEXT NOT NULL,
    model_version TEXT NOT NULL,
    target_name TEXT NOT NULL,
    risk_probability NUMERIC(10, 6) NOT NULL,
    risk_label BOOLEAN NOT NULL,
    reason TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS fact_model_scores_product_id_idx ON mart.fact_model_scores (product_id);
CREATE INDEX IF NOT EXISTS fact_model_scores_anchor_date_idx ON mart.fact_model_scores (anchor_date);
CREATE INDEX IF NOT EXISTS fact_model_scores_model_idx ON mart.fact_model_scores (model_name, model_version);
