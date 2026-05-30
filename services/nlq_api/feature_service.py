from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .answer_renderer import _extract_rows
from .config import settings
from .cube_client import CubeClient


@dataclass
class FeatureExportResult:
    rows: list[dict[str, Any]]
    metadata: dict[str, Any]


class FeatureService:
    def __init__(self, *, cube_client: CubeClient | None = None) -> None:
        self.cube_client = cube_client or CubeClient()

    def get_training_features(
        self,
        *,
        category: str = "All Beauty",
        days: int = 90,
        limit: int = 200,
    ) -> FeatureExportResult:
        metrics_rows = self._load_product_metric_features(category=category, days=days, limit=limit)
        insight_rows = self._load_review_insight_features(category=category, days=days, limit=limit)
        opportunity_rows = self._load_opportunity_features(category=category, days=days, limit=limit)
        pain_point_rows = self._load_top_pain_points(category=category, days=days, limit=max(limit * 3, 50))

        insight_by_product = {str(row["reviewInsights.productId"]): row for row in insight_rows}
        opportunity_by_product = {str(row["opportunityScores.productId"]): row for row in opportunity_rows}
        top_pain_point_by_product = self._select_top_pain_points(pain_point_rows)

        merged_rows: list[dict[str, Any]] = []
        for row in metrics_rows:
            product_id = str(row.get("productDailyMetrics.productId") or "")
            insight_row = insight_by_product.get(product_id, {})
            opportunity_row = opportunity_by_product.get(product_id, {})
            pain_point = top_pain_point_by_product.get(product_id, {})
            merged_rows.append(
                {
                    "window_end": settings.dataset_anchor_date.isoformat(),
                    "window_days": days,
                    "product_id": product_id,
                    "title": row.get("products.title"),
                    "category": row.get("products.category"),
                    "price_band": row.get("products.priceBand"),
                    "review_count_sum": _to_number(row.get("productDailyMetrics.reviewCountSum")),
                    "avg_rating_avg": _to_number(row.get("productDailyMetrics.avgRatingAvg")),
                    "negative_review_rate_avg": _to_number(row.get("productDailyMetrics.negativeReviewRateAvg")),
                    "review_velocity_7d_avg": _to_number(row.get("productDailyMetrics.reviewVelocity7dAvg")),
                    "review_velocity_30d_avg": _to_number(row.get("productDailyMetrics.reviewVelocity30dAvg")),
                    "rating_change_30d_avg": _to_number(row.get("productDailyMetrics.ratingChange30dAvg")),
                    "negative_rate_change_30d_avg": _to_number(row.get("productDailyMetrics.negativeRateChange30dAvg")),
                    "opportunity_signal_score_avg": _to_number(row.get("productDailyMetrics.opportunitySignalScoreAvg")),
                    "quality_risk_score_avg": _to_number(row.get("productDailyMetrics.qualityRiskScoreAvg")),
                    "overall_opportunity_score_avg": _to_number(opportunity_row.get("opportunityScores.overallOpportunityScoreAvg")),
                    "demand_score_avg": _to_number(opportunity_row.get("opportunityScores.demandScoreAvg")),
                    "pain_score_avg": _to_number(opportunity_row.get("opportunityScores.painScoreAvg")),
                    "competition_score_avg": _to_number(opportunity_row.get("opportunityScores.competitionScoreAvg")),
                    "price_opportunity_score_avg": _to_number(opportunity_row.get("opportunityScores.priceOpportunityScoreAvg")),
                    "content_opportunity_score_avg": _to_number(opportunity_row.get("opportunityScores.contentOpportunityScoreAvg")),
                    "insight_count": _to_number(insight_row.get("reviewInsights.insightCount")),
                    "negative_insight_count": _to_number(insight_row.get("reviewInsights.negativeInsightCount")),
                    "high_helpful_insight_count": _to_number(insight_row.get("reviewInsights.highHelpfulInsightCount")),
                    "verified_insight_count": _to_number(insight_row.get("reviewInsights.verifiedInsightCount")),
                    "top_negative_aspect": pain_point.get("reviewInsights.aspect"),
                    "top_negative_pain_point": pain_point.get("reviewInsights.painPoint"),
                    "top_negative_pain_point_count": _to_number(pain_point.get("reviewInsights.insightCount")),
                    "top_negative_pain_point_helpful_count": _to_number(pain_point.get("reviewInsights.highHelpfulInsightCount")),
                }
            )

        metadata = {
            "category": category,
            "days": days,
            "anchor_date": settings.dataset_anchor_date.isoformat(),
            "row_count": len(merged_rows),
            "sources": ["productDailyMetrics", "reviewInsights", "opportunityScores"],
        }
        return FeatureExportResult(rows=merged_rows, metadata=metadata)

    def export_training_features_csv(
        self,
        *,
        output_path: Path,
        category: str = "All Beauty",
        days: int = 90,
        limit: int = 200,
    ) -> FeatureExportResult:
        result = self.get_training_features(category=category, days=days, limit=limit)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = list(result.rows[0].keys()) if result.rows else []
        with output_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for row in result.rows:
                writer.writerow(row)
        result.metadata["output_path"] = str(output_path)
        return result

    def _load_product_metric_features(self, *, category: str, days: int, limit: int) -> list[dict[str, Any]]:
        query = {
            "measures": [
                "productDailyMetrics.reviewCountSum",
                "productDailyMetrics.avgRatingAvg",
                "productDailyMetrics.negativeReviewRateAvg",
                "productDailyMetrics.reviewVelocity7dAvg",
                "productDailyMetrics.reviewVelocity30dAvg",
                "productDailyMetrics.ratingChange30dAvg",
                "productDailyMetrics.negativeRateChange30dAvg",
                "productDailyMetrics.opportunitySignalScoreAvg",
                "productDailyMetrics.qualityRiskScoreAvg",
            ],
            "dimensions": [
                "productDailyMetrics.productId",
                "products.title",
                "products.category",
                "products.priceBand",
            ],
            "filters": [{"member": "products.category", "operator": "equals", "values": [_normalize_category(category)]}],
            "timeDimensions": [self._time_dimension("productDailyMetrics.date", days)],
            "order": {"productDailyMetrics.reviewCountSum": "desc"},
            "limit": limit,
        }
        result = self.cube_client.load(query)
        if not result.ok:
            raise RuntimeError(result.error or "Cube query failed for product features")
        return _extract_rows(result.payload)

    def _load_review_insight_features(self, *, category: str, days: int, limit: int) -> list[dict[str, Any]]:
        query = {
            "measures": [
                "reviewInsights.insightCount",
                "reviewInsights.negativeInsightCount",
                "reviewInsights.highHelpfulInsightCount",
                "reviewInsights.verifiedInsightCount",
            ],
            "dimensions": [
                "reviewInsights.productId",
                "products.title",
                "products.category",
            ],
            "filters": [{"member": "products.category", "operator": "equals", "values": [_normalize_category(category)]}],
            "timeDimensions": [self._time_dimension("reviewInsights.reviewDate", days)],
            "order": {"reviewInsights.insightCount": "desc"},
            "limit": limit,
        }
        result = self.cube_client.load(query)
        if not result.ok:
            raise RuntimeError(result.error or "Cube query failed for insight features")
        return _extract_rows(result.payload)

    def _load_top_pain_points(self, *, category: str, days: int, limit: int) -> list[dict[str, Any]]:
        query = {
            "measures": [
                "reviewInsights.insightCount",
                "reviewInsights.highHelpfulInsightCount",
            ],
            "dimensions": [
                "reviewInsights.productId",
                "products.title",
                "reviewInsights.aspect",
                "reviewInsights.painPoint",
            ],
            "filters": [{"member": "products.category", "operator": "equals", "values": [_normalize_category(category)]}],
            "segments": ["reviewInsights.negativeEvidence"],
            "timeDimensions": [self._time_dimension("reviewInsights.reviewDate", days)],
            "order": {"reviewInsights.insightCount": "desc"},
            "limit": limit,
        }
        result = self.cube_client.load(query)
        if not result.ok:
            raise RuntimeError(result.error or "Cube query failed for pain point features")
        return _extract_rows(result.payload)

    def _load_opportunity_features(self, *, category: str, days: int, limit: int) -> list[dict[str, Any]]:
        query = {
            "measures": [
                "opportunityScores.overallOpportunityScoreAvg",
                "opportunityScores.demandScoreAvg",
                "opportunityScores.painScoreAvg",
                "opportunityScores.competitionScoreAvg",
                "opportunityScores.priceOpportunityScoreAvg",
                "opportunityScores.contentOpportunityScoreAvg",
            ],
            "dimensions": [
                "opportunityScores.productId",
                "products.title",
                "products.category",
            ],
            "filters": [{"member": "products.category", "operator": "equals", "values": [_normalize_category(category)]}],
            "timeDimensions": [self._time_dimension("opportunityScores.date", days)],
            "order": {"opportunityScores.overallOpportunityScoreAvg": "desc"},
            "limit": limit,
        }
        result = self.cube_client.load(query)
        if not result.ok:
            raise RuntimeError(result.error or "Cube query failed for opportunity features")
        return _extract_rows(result.payload)

    @staticmethod
    def _select_top_pain_points(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        top_by_product: dict[str, dict[str, Any]] = {}
        for row in rows:
            product_id = str(row.get("reviewInsights.productId") or "")
            if not product_id or product_id in top_by_product:
                continue
            top_by_product[product_id] = row
        return top_by_product

    @staticmethod
    def _time_dimension(dimension: str, days: int) -> dict[str, Any]:
        end = settings.dataset_anchor_date
        start = end.fromordinal(end.toordinal() - (days - 1))
        return {"dimension": dimension, "dateRange": [start.isoformat(), end.isoformat()]}


def _normalize_category(category: str) -> str:
    normalized = (category or "").strip().lower()
    if normalized in {"beauty", "all beauty"}:
        return "All Beauty"
    return category


def _to_number(value: Any) -> float | int | None:
    if value in (None, ""):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if abs(number - round(number)) < 1e-9:
        return int(round(number))
    return number
