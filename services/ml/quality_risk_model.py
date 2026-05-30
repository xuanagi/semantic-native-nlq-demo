from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import psycopg

from services.nlq_api.config import settings
from warehouse.ingest.load_postgres import copy_dataframe, get_conninfo


MODEL_NAME = "quality_risk_lgbm"
TARGET_NAME = "future_quality_risk_30d"
DEFAULT_SAMPLE_MOD = 7
DEFAULT_FUTURE_NEGATIVE_RATE_THRESHOLD = 0.05
DEFAULT_FUTURE_RATING_DELTA_THRESHOLD = -0.20

FEATURE_COLUMNS = [
    "review_velocity_30d",
    "avg_rating",
    "negative_review_rate",
    "rating_change_30d",
    "negative_rate_change_30d",
    "negative_insight_90d",
    "high_helpful_negative_insight_90d",
    "rating_number",
    "demand_score",
    "pain_score",
    "competition_score",
    "price_opportunity_score",
    "content_opportunity_score",
    "overall_opportunity_score",
]


@dataclass
class TrainingBundle:
    frame: pd.DataFrame
    feature_frame: pd.DataFrame
    labels: pd.Series


def fetch_training_frame(
    *,
    category: str = "All Beauty",
    sample_mod: int = DEFAULT_SAMPLE_MOD,
    future_negative_rate_threshold: float = DEFAULT_FUTURE_NEGATIVE_RATE_THRESHOLD,
    future_rating_delta_threshold: float = DEFAULT_FUTURE_RATING_DELTA_THRESHOLD,
) -> pd.DataFrame:
    sql = """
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
        COALESCE(pdm.rating_change_30d, 0)::NUMERIC(10, 4) AS rating_change_30d,
        COALESCE(pdm.negative_rate_change_30d, 0)::NUMERIC(10, 4) AS negative_rate_change_30d,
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
        )::INTEGER AS high_helpful_negative_insight_90d,
        ops.demand_score,
        ops.pain_score,
        ops.competition_score,
        ops.price_opportunity_score,
        ops.content_opportunity_score,
        ops.overall_opportunity_score,
        LEAD(pdm.negative_review_rate, 30) OVER (
            PARTITION BY pdm.product_id
            ORDER BY pdm.date
        ) - pdm.negative_review_rate AS future_negative_rate_delta,
        LEAD(pdm.avg_rating, 30) OVER (
            PARTITION BY pdm.product_id
            ORDER BY pdm.date
        ) - pdm.avg_rating AS future_rating_delta
    FROM mart.fact_product_daily_metrics AS pdm
    JOIN mart.dim_products AS dp
      ON dp.product_id = pdm.product_id
    JOIN mart.fact_opportunity_scores AS ops
      ON ops.product_id = pdm.product_id
     AND ops.date = pdm.date
    LEFT JOIN insight_daily AS id
      ON id.product_id = pdm.product_id
     AND id.date = pdm.date
    WHERE dp.category = %(category)s
)
SELECT
    product_id,
    category,
    date,
    price_band,
    rating_number,
    review_velocity_30d,
    avg_rating,
    negative_review_rate,
    rating_change_30d,
    negative_rate_change_30d,
    negative_insight_90d,
    high_helpful_negative_insight_90d,
    demand_score,
    pain_score,
    competition_score,
    price_opportunity_score,
    content_opportunity_score,
    overall_opportunity_score,
    future_negative_rate_delta,
    future_rating_delta,
    CASE
        WHEN future_negative_rate_delta >= %(future_negative_rate_threshold)s
          OR future_rating_delta <= %(future_rating_delta_threshold)s
        THEN 1 ELSE 0
    END AS label
FROM base
WHERE future_negative_rate_delta IS NOT NULL
  AND future_rating_delta IS NOT NULL
  AND EXTRACT(DOY FROM date)::INTEGER %% %(sample_mod)s = 0
"""
    with psycopg.connect(get_conninfo()) as conn:
        return pd.read_sql_query(
            sql,
            conn,
            params={
                "category": category,
                "sample_mod": sample_mod,
                "future_negative_rate_threshold": future_negative_rate_threshold,
                "future_rating_delta_threshold": future_rating_delta_threshold,
            },
        )


def fetch_inference_frame(
    *,
    category: str = "All Beauty",
    anchor_date: str | None = None,
) -> pd.DataFrame:
    anchor_date = anchor_date or settings.dataset_anchor_date.isoformat()
    sql = """
WITH latest_snapshot AS (
    SELECT
        pdm.product_id,
        MAX(pdm.date) AS latest_date
    FROM mart.fact_product_daily_metrics AS pdm
    JOIN mart.dim_products AS dp
      ON dp.product_id = pdm.product_id
    WHERE dp.category = %(category)s
      AND pdm.date <= %(anchor_date)s::date
    GROUP BY pdm.product_id
),
base AS (
    SELECT
        pdm.product_id,
        dp.category,
        pdm.date,
        dp.price_band,
        COALESCE(ops.competition_proxy_rating_number, 0)::INTEGER AS rating_number,
        COALESCE(pdm.review_velocity_30d, 0)::NUMERIC(10, 4) AS review_velocity_30d,
        COALESCE(pdm.avg_rating, 0)::NUMERIC(10, 4) AS avg_rating,
        COALESCE(pdm.negative_review_rate, 0)::NUMERIC(10, 4) AS negative_review_rate,
        COALESCE(pdm.rating_change_30d, 0)::NUMERIC(10, 4) AS rating_change_30d,
        COALESCE(pdm.negative_rate_change_30d, 0)::NUMERIC(10, 4) AS negative_rate_change_30d,
        COALESCE(ops.negative_insight_90d, 0)::INTEGER AS negative_insight_90d,
        COALESCE(ops.high_helpful_negative_insight_90d, 0)::INTEGER AS high_helpful_negative_insight_90d,
        ops.demand_score,
        ops.pain_score,
        ops.competition_score,
        ops.price_opportunity_score,
        ops.content_opportunity_score,
        ops.overall_opportunity_score
    FROM mart.fact_product_daily_metrics AS pdm
    JOIN mart.dim_products AS dp
      ON dp.product_id = pdm.product_id
    JOIN latest_snapshot AS snap
      ON snap.product_id = pdm.product_id
     AND snap.latest_date = pdm.date
    JOIN mart.fact_opportunity_scores AS ops
      ON ops.product_id = pdm.product_id
     AND ops.date = pdm.date
    WHERE dp.category = %(category)s
)
SELECT * FROM base
"""
    with psycopg.connect(get_conninfo()) as conn:
        return pd.read_sql_query(
            sql,
            conn,
            params={"category": category, "anchor_date": anchor_date},
        )


def build_training_bundle(frame: pd.DataFrame) -> TrainingBundle:
    features = prepare_feature_matrix(frame)
    labels = frame["label"].astype(int)
    return TrainingBundle(frame=frame, feature_frame=features, labels=labels)


def prepare_feature_matrix(frame: pd.DataFrame, *, feature_columns: list[str] | None = None) -> pd.DataFrame:
    base_columns = list(feature_columns or FEATURE_COLUMNS)
    numeric = frame[base_columns].copy()
    numeric = numeric.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    encoded = pd.get_dummies(frame["price_band"].fillna("unknown"), prefix="price_band")
    return pd.concat([numeric, encoded], axis=1)


def align_feature_matrix(frame: pd.DataFrame, expected_columns: list[str]) -> pd.DataFrame:
    aligned = frame.copy()
    for column in expected_columns:
        if column not in aligned.columns:
            aligned[column] = 0.0
    return aligned[expected_columns]


def split_train_valid(bundle: TrainingBundle, *, train_fraction: float = 0.8) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    ordered_dates = sorted(pd.to_datetime(bundle.frame["date"]).dt.date.unique())
    cutoff_index = max(1, int(len(ordered_dates) * train_fraction)) - 1
    cutoff_date = ordered_dates[cutoff_index]
    train_mask = pd.to_datetime(bundle.frame["date"]).dt.date <= cutoff_date
    return (
        bundle.feature_frame.loc[train_mask].copy(),
        bundle.feature_frame.loc[~train_mask].copy(),
        bundle.labels.loc[train_mask].copy(),
        bundle.labels.loc[~train_mask].copy(),
    )


def save_model_artifact(
    *,
    output_path: Path,
    model: Any,
    feature_columns: list[str],
    metrics: dict[str, Any],
    model_name: str,
    model_version: str,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "model": model,
        "feature_columns": feature_columns,
        "metrics": metrics,
        "model_name": model_name,
        "model_version": model_version,
        "target_name": TARGET_NAME,
    }
    joblib.dump(artifact, output_path)


def load_model_artifact(path: Path) -> dict[str, Any]:
    return joblib.load(path)


def ensure_model_scores_table() -> None:
    sql_path = Path(__file__).resolve().parents[2] / "warehouse" / "marts" / "fact_model_scores.sql"
    sql = sql_path.read_text(encoding="utf-8")
    with psycopg.connect(get_conninfo(), autocommit=False) as conn:
        with conn.cursor() as cur:
            cur.execute(sql)
        conn.commit()


def persist_model_scores(frame: pd.DataFrame) -> None:
    columns = [
        "product_id",
        "category",
        "anchor_date",
        "model_name",
        "model_version",
        "target_name",
        "risk_probability",
        "risk_label",
        "reason",
    ]
    payload = frame[columns].copy()
    with psycopg.connect(get_conninfo(), autocommit=False) as conn:
        with conn.cursor() as cur:
            first = payload.iloc[0]
            cur.execute(
                """
                DELETE FROM mart.fact_model_scores
                WHERE anchor_date = %s
                  AND category = %s
                  AND model_name = %s
                  AND model_version = %s
                  AND target_name = %s
                """,
                (
                    first["anchor_date"],
                    first["category"],
                    first["model_name"],
                    first["model_version"],
                    first["target_name"],
                ),
            )
        conn.commit()
        copy_dataframe(conn, payload, "mart.fact_model_scores")


def build_prediction_reason(row: pd.Series) -> str:
    reasons: list[str] = []
    negative_delta = _to_float(row.get("negative_rate_change_30d"))
    avg_rating = _to_float(row.get("avg_rating"))
    review_velocity = _to_float(row.get("review_velocity_30d"))
    negative_insights = _to_float(row.get("negative_insight_90d"))
    high_helpful = _to_float(row.get("high_helpful_negative_insight_90d"))

    if negative_delta >= 0.05:
        reasons.append("近 30 天差评率上升明显")
    elif negative_delta > 0:
        reasons.append("近 30 天差评率持续抬升")

    if avg_rating <= 4.0:
        reasons.append("平均评分已经落到 4.0 以下")
    elif avg_rating <= 4.2:
        reasons.append("平均评分接近风险阈值")

    if review_velocity >= 20:
        reasons.append("评论增长快，风险扩散速度更高")
    elif review_velocity >= 10:
        reasons.append("评论活跃度较高，需要优先跟踪")

    if negative_insights >= 8:
        reasons.append("负向评论洞察在过去 90 天内集中出现")

    if high_helpful >= 3:
        reasons.append("高帮助度差评提供了较强证据")

    return "；".join(reasons) if reasons else "模型认为该商品在未来 30 天存在风险抬升概率"


def _to_float(value: Any) -> float:
    try:
        if value in (None, ""):
            return 0.0
        return float(value)
    except (TypeError, ValueError):
        return 0.0
