from __future__ import annotations

from datetime import date
from typing import Any

from .query_planner import QueryPlan


def _extract_rows(payload: dict[str, Any]) -> list[dict[str, Any]]:
    if "data" in payload and isinstance(payload["data"], list):
        return payload["data"]
    results = payload.get("results")
    if isinstance(results, list) and results:
        return results[0].get("data", [])
    return []


class AnswerRenderer:
    def render_plan_only(self, plan: QueryPlan) -> dict[str, Any]:
        return {
            "mode": "plan",
            "title": plan.title,
            "summary": "已生成受控 Cube query，当前未执行真实查询。",
            "plan": plan.to_dict(),
            "audit": self.build_audit(plan.intent, plan.query),
        }

    def render_executed(self, plan: QueryPlan, payload: dict[str, Any]) -> dict[str, Any]:
        rows = self._post_process_rows(plan.intent, _extract_rows(payload))
        summary = self._summary_for_rows(plan.intent, rows)
        return {
            "mode": "execute",
            "title": plan.title,
            "summary": summary,
            "rowCount": len(rows),
            "rows": rows,
            "query": plan.query,
            "assumptions": plan.assumptions,
            "postProcessing": plan.post_processing,
            "audit": self.build_audit(plan.intent, plan.query),
            "entities": self.build_entities(rows),
            "evidence": self.empty_evidence(),
            "supportingReviews": [],
            "painPointSummary": [],
            "scoreBreakdown": self.empty_score_breakdown(),
        }

    @staticmethod
    def build_audit(intent: str, query: dict[str, Any]) -> dict[str, Any]:
        time_dimensions = query.get("timeDimensions") or []
        first_time_dimension = time_dimensions[0] if time_dimensions else {}
        members = {
            "measures": list(query.get("measures") or []),
            "dimensions": list(query.get("dimensions") or []),
            "segments": list(query.get("segments") or []),
            "filters": list(query.get("filters") or []),
        }
        return {
            "intent": intent,
            "dateRange": first_time_dimension.get("dateRange"),
            "timeDimension": first_time_dimension.get("dimension"),
            "members": members,
        }

    @staticmethod
    def build_entities(rows: list[dict[str, Any]], *, limit: int = 5) -> list[dict[str, Any]]:
        entities: list[dict[str, Any]] = []
        seen: set[str] = set()
        for row in rows:
            product_id = (
                row.get("modelScores.productId")
                or row.get("opportunityScores.productId")
                or row.get("productDailyMetrics.productId")
                or row.get("reviews.productId")
                or row.get("products.productId")
            )
            title = row.get("products.title") or row.get("product_title")
            if not product_id and not title:
                continue
            entity_key = str(product_id or title)
            if entity_key in seen:
                continue
            seen.add(entity_key)
            entities.append(
                {
                    "productId": product_id,
                    "title": title,
                    "category": row.get("products.category"),
                    "priceBand": row.get("products.priceBand"),
                }
            )
            if len(entities) >= limit:
                break
        return entities

    @staticmethod
    def empty_evidence() -> dict[str, Any]:
        return {
            "attached": False,
            "strategy": None,
            "supportingReviews": [],
            "painPointSummary": [],
        }

    @staticmethod
    def empty_score_breakdown() -> dict[str, Any]:
        return {
            "attached": False,
            "scoreType": None,
            "topEntity": None,
            "topReason": None,
            "components": [],
        }

    @staticmethod
    def _post_process_rows(intent: str, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if intent == "fast_growth_low_rating_products":
            filtered = [row for row in rows if _to_float(row.get("productDailyMetrics.avgRatingAvg")) <= 4.0]
            return filtered or rows

        if intent == "highest_verified_review_rate_products":
            filtered = [row for row in rows if _to_float(row.get("reviews.reviewCount")) >= 5]
            return filtered or rows

        return rows

    @staticmethod
    def _summary_for_rows(intent: str, rows: list[dict[str, Any]]) -> str:
        if not rows:
            return "查询已执行，但当前没有返回数据。"

        first = rows[0]

        if intent == "growth_by_price_band":
            band = first.get("products.priceBand", "unknown")
            growth = _format_decimal(first.get("productDailyMetrics.reviewVelocity30dAvg"))
            return f"当前结果里评论增长最快的价格带是 {band}，30 日评论速度均值约为 {growth}。"

        if intent == "growth_and_negative_rate_by_price_band":
            band = first.get("products.priceBand", "unknown")
            growth = _format_decimal(first.get("productDailyMetrics.reviewVelocity30dAvg"))
            rate_delta = _format_decimal(first.get("productDailyMetrics.negativeRateChange30dAvg"))
            return f"当前最值得关注的价格带是 {band}，30 日评论速度约为 {growth}，同时差评率变化约为 {rate_delta}。"

        if intent == "high_opportunity_signal_products":
            product = first.get("products.title", first.get("opportunityScores.productId", "unknown"))
            signal = _format_decimal(first.get("opportunityScores.overallOpportunityScoreAvg"))
            reason = first.get("opportunityScores.reason")
            if reason:
                return f"当前机会信号最高的商品是 {product}，机会分数均值约为 {signal}。主要依据：{reason}。"
            return f"当前机会信号最高的商品是 {product}，机会分数均值约为 {signal}。"

        if intent == "high_quality_risk_products":
            product = first.get("products.title", first.get("productDailyMetrics.productId", "unknown"))
            signal = _format_decimal(first.get("productDailyMetrics.qualityRiskScoreAvg"))
            reason = first.get("qualityRisk.reason")
            if reason:
                return f"当前质量风险信号最高的商品是 {product}，质量风险信号均值约为 {signal}。主要依据：{reason}。"
            return f"当前质量风险信号最高的商品是 {product}，质量风险信号均值约为 {signal}。"

        if intent == "helpful_negative_reviews_products":
            product = first.get("products.title", first.get("products.productId", "unknown"))
            votes = _format_decimal(first.get("reviews.helpfulVoteTotal"))
            return f"当前高帮助度差评最集中的商品是 {product}，帮助度投票合计约为 {votes}。"

        if intent == "highest_verified_review_rate_products":
            product = first.get("products.title", first.get("products.productId", "unknown"))
            rate = _format_decimal(first.get("reviews.verifiedReviewRate"))
            return f"当前已验证购买评论占比最高的商品是 {product}，占比约为 {rate}。"

        if intent == "high_negative_rate_products":
            product = first.get("products.title", first.get("productDailyMetrics.productId", "unknown"))
            rate = _format_decimal(first.get("productDailyMetrics.negativeReviewRateAvg"))
            return f"当前差评率最高的商品是 {product}，平均差评率约为 {rate}。"

        if intent == "fast_growth_low_rating_products":
            product = first.get("products.title", first.get("productDailyMetrics.productId", "unknown"))
            growth = _format_decimal(first.get("productDailyMetrics.reviewVelocity30dAvg"))
            rating = _format_decimal(first.get("productDailyMetrics.avgRatingAvg"))
            return f"当前增长领先且评分偏低的商品包括 {product}，30 日评论速度约为 {growth}，平均评分约为 {rating}。"

        if intent == "price_band_rating_summary":
            band = first.get("products.priceBand", "unknown")
            count = _format_decimal(first.get("reviews.reviewCount"))
            rating = _format_decimal(first.get("reviews.avgRating"))
            return f"当前评论量最高的价格带是 {band}，评论量约为 {count}，平均评分约为 {rating}。"

        return "查询已执行。"


def _to_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _format_decimal(value: Any) -> str:
    try:
        return f"{float(value):.2f}"
    except (TypeError, ValueError):
        return "n/a"


def parse_date_range_days(date_range: Any) -> int | None:
    if not isinstance(date_range, list) or len(date_range) != 2:
        return None
    try:
        start = date.fromisoformat(str(date_range[0]))
        end = date.fromisoformat(str(date_range[1]))
    except ValueError:
        return None
    return (end - start).days + 1
