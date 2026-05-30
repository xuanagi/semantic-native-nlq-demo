from __future__ import annotations

from datetime import timedelta
from typing import Any

import psycopg
from psycopg.rows import dict_row

from .config import settings


class EvidenceService:
    def __init__(self, *, default_model_name: str = "heuristic_review_insights", default_model_version: str = "v1") -> None:
        self.default_model_name = default_model_name
        self.default_model_version = default_model_version

    def fetch_supporting_reviews(
        self,
        *,
        product_ids: list[str] | None = None,
        sentiment_label: str | None = "negative",
        aspect: str | None = None,
        pain_point: str | None = None,
        days: int = 180,
        limit: int = 8,
        high_helpful_only: bool = False,
    ) -> list[dict[str, Any]]:
        clauses = [
            "i.model_name = %(model_name)s",
            "i.model_version = %(model_version)s",
            "i.review_date BETWEEN %(start_date)s AND %(end_date)s",
        ]
        params: dict[str, Any] = {
            "model_name": self.default_model_name,
            "model_version": self.default_model_version,
            "start_date": settings.dataset_anchor_date - timedelta(days=max(days - 1, 0)),
            "end_date": settings.dataset_anchor_date,
            "limit": limit,
        }
        if product_ids:
            clauses.append("i.product_id = ANY(%(product_ids)s)")
            params["product_ids"] = product_ids
        if sentiment_label:
            clauses.append("i.sentiment_label = %(sentiment_label)s")
            params["sentiment_label"] = sentiment_label
        if aspect:
            clauses.append("i.aspect = %(aspect)s")
            params["aspect"] = aspect
        if pain_point:
            clauses.append("i.pain_point = %(pain_point)s")
            params["pain_point"] = pain_point
        if high_helpful_only:
            clauses.append("i.is_high_helpful = true")

        sql = f"""
            SELECT
                i.product_id,
                p.title AS product_title,
                i.review_id,
                i.review_date,
                i.sentiment_label,
                i.aspect,
                i.pain_point,
                i.evidence_span,
                r.rating,
                r.review_title,
                LEFT(r.review_text, 480) AS review_text,
                r.helpful_votes,
                r.verified_purchase
            FROM mart.fact_review_insights i
            JOIN mart.fact_reviews r ON r.review_id = i.review_id
            JOIN mart.dim_products p ON p.product_id = i.product_id
            WHERE {" AND ".join(clauses)}
            ORDER BY
                i.is_high_helpful DESC,
                r.helpful_votes DESC,
                i.review_date DESC NULLS LAST
            LIMIT %(limit)s
        """
        with self._connect() as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                cur.execute(sql, params)
                return list(cur.fetchall())

    def fetch_pain_point_summary(
        self,
        *,
        product_ids: list[str] | None = None,
        sentiment_label: str = "negative",
        days: int = 180,
        limit: int = 12,
    ) -> list[dict[str, Any]]:
        clauses = [
            "i.model_name = %(model_name)s",
            "i.model_version = %(model_version)s",
            "i.review_date BETWEEN %(start_date)s AND %(end_date)s",
            "i.sentiment_label = %(sentiment_label)s",
        ]
        params: dict[str, Any] = {
            "model_name": self.default_model_name,
            "model_version": self.default_model_version,
            "start_date": settings.dataset_anchor_date - timedelta(days=max(days - 1, 0)),
            "end_date": settings.dataset_anchor_date,
            "sentiment_label": sentiment_label,
            "limit": limit,
        }
        if product_ids:
            clauses.append("i.product_id = ANY(%(product_ids)s)")
            params["product_ids"] = product_ids

        sql = f"""
            SELECT
                i.product_id,
                p.title AS product_title,
                i.aspect,
                i.pain_point,
                COUNT(*)::INTEGER AS insight_count,
                SUM(CASE WHEN i.is_high_helpful THEN 1 ELSE 0 END)::INTEGER AS high_helpful_count
            FROM mart.fact_review_insights i
            JOIN mart.dim_products p ON p.product_id = i.product_id
            WHERE {" AND ".join(clauses)}
            GROUP BY i.product_id, p.title, i.aspect, i.pain_point
            ORDER BY insight_count DESC, high_helpful_count DESC, product_title ASC
            LIMIT %(limit)s
        """
        with self._connect() as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                cur.execute(sql, params)
                return list(cur.fetchall())

    def _connect(self) -> psycopg.Connection[Any]:
        return psycopg.connect(
            host=settings.postgres_host,
            port=settings.postgres_port,
            dbname=settings.postgres_db,
            user=settings.postgres_user,
            password=settings.postgres_password,
        )
