from __future__ import annotations

from typing import Any

from .answer_renderer import AnswerRenderer, _extract_rows, parse_date_range_days
from .config import settings
from .cube_client import CubeClient
from .evidence_service import EvidenceService
from .query_planner import QueryPlanner


class AgentToolService:
    def __init__(
        self,
        *,
        cube_client: CubeClient | None = None,
        evidence_service: EvidenceService | None = None,
        planner: QueryPlanner | None = None,
        renderer: AnswerRenderer | None = None,
    ) -> None:
        self.cube_client = cube_client or CubeClient()
        self.evidence_service = evidence_service or EvidenceService()
        self.planner = planner or QueryPlanner()
        self.renderer = renderer or AnswerRenderer()

    def ask_metric(self, question: str, *, include_evidence: bool = True, evidence_limit: int = 6) -> dict[str, Any]:
        plan = self.planner.plan(question)
        result = self.cube_client.load(plan.query)
        if not result.ok:
            raise RuntimeError(result.error or "Cube query failed")
        rendered = self.renderer.render_executed(plan, result.payload)
        if include_evidence:
            self.enrich_response(rendered, intent=plan.intent, limit=evidence_limit)
        rendered["tool"] = "ask_metric"
        return rendered

    def find_opportunity_products(
        self,
        *,
        category: str = "All Beauty",
        days: int = 90,
        limit: int = 5,
        include_evidence: bool = True,
    ) -> dict[str, Any]:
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
                "products.priceBand",
            ],
            "filters": [{"member": "products.category", "operator": "equals", "values": [_normalize_category(category)]}],
            "timeDimensions": [self._time_dimension("opportunityScores.date", days)],
            "segments": ["opportunityScores.highPotential"],
            "order": {"opportunityScores.overallOpportunityScoreAvg": "desc"},
            "limit": limit,
        }
        result = self.cube_client.load(query)
        if not result.ok:
            raise RuntimeError(result.error or "Cube query failed")
        rows = self.renderer._post_process_rows("high_opportunity_signal_products", _extract_rows(result.payload))
        rows = self._attach_opportunity_reasons(rows, days=days)
        response = {
            "tool": "find_opportunity_products",
            "title": "机会信号候选商品",
            "summary": self.renderer._summary_for_rows("high_opportunity_signal_products", rows),
            "query": query,
            "assumptions": [
                "机会信号来自规则版 opportunity scores 表，而不是独立训练模型",
                f"时间窗口按数据集尾日 {settings.dataset_anchor_date.isoformat()} 回看 {days} 天",
            ],
            "rowCount": len(rows),
            "rows": rows,
            "audit": self.renderer.build_audit("high_opportunity_signal_products", query),
            "entities": self.renderer.build_entities(rows),
            "evidence": self.renderer.empty_evidence(),
            "supportingReviews": [],
            "painPointSummary": [],
            "scoreBreakdown": self._build_opportunity_score_breakdown(rows),
        }
        if include_evidence:
            self.enrich_response(response, intent="high_opportunity_signal_products", limit=8, min_days=max(days, 180))
        return response

    def detect_quality_risk_products(
        self,
        *,
        category: str = "All Beauty",
        days: int = 90,
        limit: int = 5,
        include_evidence: bool = True,
    ) -> dict[str, Any]:
        query = {
            "measures": [
                "productDailyMetrics.qualityRiskScoreAvg",
                "productDailyMetrics.negativeRateChange30dAvg",
                "productDailyMetrics.avgRatingAvg",
                "productDailyMetrics.reviewVelocity30dAvg",
            ],
            "dimensions": [
                "productDailyMetrics.productId",
                "products.title",
                "products.category",
                "products.priceBand",
            ],
            "filters": [{"member": "products.category", "operator": "equals", "values": [_normalize_category(category)]}],
            "timeDimensions": [self._time_dimension("productDailyMetrics.date", days)],
            "order": {"productDailyMetrics.qualityRiskScoreAvg": "desc"},
            "limit": limit,
        }
        result = self.cube_client.load(query)
        if not result.ok:
            raise RuntimeError(result.error or "Cube query failed")
        rows = self.renderer._post_process_rows("high_quality_risk_products", _extract_rows(result.payload))
        rows = self._attach_quality_risk_reasons(rows)
        response = {
            "tool": "detect_quality_risk_products",
            "title": "质量风险候选商品",
            "summary": self.renderer._summary_for_rows("high_quality_risk_products", rows),
            "query": query,
            "assumptions": [
                "质量风险来自 Cube 语义层中的启发式指标",
                f"时间窗口按数据集尾日 {settings.dataset_anchor_date.isoformat()} 回看 {days} 天",
            ],
            "rowCount": len(rows),
            "rows": rows,
            "audit": self.renderer.build_audit("high_quality_risk_products", query),
            "entities": self.renderer.build_entities(rows),
            "evidence": self.renderer.empty_evidence(),
            "supportingReviews": [],
            "painPointSummary": [],
            "scoreBreakdown": self._build_quality_risk_score_breakdown(rows),
        }
        if include_evidence:
            self.enrich_response(response, intent="high_quality_risk_products", limit=8, min_days=max(days, 180))
        return response

    def get_model_quality_risk_products(
        self,
        *,
        category: str = "All Beauty",
        limit: int = 5,
        include_evidence: bool = True,
    ) -> dict[str, Any]:
        anchor_date = settings.dataset_anchor_date.isoformat()
        query = {
            "measures": [
                "modelScores.riskProbabilityAvg",
                "modelScores.highRiskCount",
            ],
            "dimensions": [
                "modelScores.productId",
                "products.title",
                "products.category",
                "products.priceBand",
                "modelScores.reason",
                "modelScores.modelVersion",
            ],
            "filters": [{"member": "products.category", "operator": "equals", "values": [_normalize_category(category)]}],
            "timeDimensions": [{"dimension": "modelScores.anchorDate", "dateRange": [anchor_date, anchor_date]}],
            "segments": ["modelScores.highRisk"],
            "order": {"modelScores.riskProbabilityAvg": "desc"},
            "limit": limit,
        }
        result = self.cube_client.load(query)
        if not result.ok:
            raise RuntimeError(result.error or "Cube query failed")
        rows = self.renderer._post_process_rows("model_quality_risk_products", _extract_rows(result.payload))
        response = {
            "tool": "get_model_quality_risk_products",
            "title": "模型预测高风险商品",
            "summary": self._summary_for_model_risk_rows(rows),
            "query": query,
            "assumptions": [
                "当前模型为 LightGBM 二分类模型",
                f"风险分数来自 anchor date = {anchor_date} 的最新推理结果",
            ],
            "rowCount": len(rows),
            "rows": rows,
            "audit": self.renderer.build_audit("model_quality_risk_products", query),
            "entities": self.renderer.build_entities(rows),
            "evidence": self.renderer.empty_evidence(),
            "supportingReviews": [],
            "painPointSummary": [],
            "scoreBreakdown": self._build_model_quality_risk_breakdown(rows),
        }
        if include_evidence:
            self.enrich_response(response, intent="model_quality_risk_products", limit=8, min_days=180)
        return response

    @staticmethod
    def _time_dimension(dimension: str, days: int) -> dict[str, Any]:
        end = settings.dataset_anchor_date
        start = end.fromordinal(end.toordinal() - (days - 1))
        return {"dimension": dimension, "dateRange": [start.isoformat(), end.isoformat()]}

    def enrich_response(
        self,
        payload: dict[str, Any],
        *,
        intent: str,
        limit: int = 6,
        min_days: int | None = None,
    ) -> dict[str, Any]:
        if "audit" not in payload:
            payload["audit"] = self.renderer.build_audit(intent, payload.get("query") or {})
        if "entities" not in payload:
            payload["entities"] = self.renderer.build_entities(payload.get("rows", []))
        if "evidence" not in payload:
            payload["evidence"] = self.renderer.empty_evidence()
        if "scoreBreakdown" not in payload:
            payload["scoreBreakdown"] = self.renderer.empty_score_breakdown()

        query_days = parse_date_range_days((payload.get("audit") or {}).get("dateRange"))
        if intent == "high_opportunity_signal_products":
            payload["rows"] = self._attach_opportunity_reasons(
                payload.get("rows", []),
                days=max(filter(None, [query_days, min_days, 90])),
            )
            payload["summary"] = self.renderer._summary_for_rows(intent, payload.get("rows", []))
            payload["scoreBreakdown"] = self._build_opportunity_score_breakdown(payload.get("rows", []))
        elif intent == "high_quality_risk_products":
            payload["rows"] = self._attach_quality_risk_reasons(payload.get("rows", []))
            payload["summary"] = self.renderer._summary_for_rows(intent, payload.get("rows", []))
            payload["scoreBreakdown"] = self._build_quality_risk_score_breakdown(payload.get("rows", []))

        strategy = _evidence_strategy_for_intent(intent)
        if strategy is None:
            payload["supportingReviews"] = []
            payload["painPointSummary"] = []
            payload["evidence"] = {
                "attached": False,
                "strategy": None,
                "supportingReviews": [],
                "painPointSummary": [],
            }
            return payload

        days = max(filter(None, [query_days, min_days, strategy["default_days"]]))
        product_ids = _extract_product_ids(payload.get("rows", []))
        if not product_ids:
            payload["supportingReviews"] = []
            payload["painPointSummary"] = []
            payload["evidence"] = {
                "attached": False,
                "strategy": strategy["name"],
                "supportingReviews": [],
                "painPointSummary": [],
            }
            return
        supporting_reviews = self.evidence_service.fetch_supporting_reviews(
            product_ids=product_ids,
            days=days,
            limit=limit,
            sentiment_label=strategy["sentiment_label"],
            high_helpful_only=strategy["high_helpful_only"],
        )
        pain_point_summary = self.evidence_service.fetch_pain_point_summary(
            product_ids=product_ids,
            days=days,
            limit=limit,
            sentiment_label=strategy["sentiment_label"] or "negative",
        )
        evidence_payload = {
            "attached": True,
            "strategy": strategy["name"],
            "supportingReviews": supporting_reviews,
            "painPointSummary": pain_point_summary,
        }
        payload["supportingReviews"] = supporting_reviews
        payload["painPointSummary"] = pain_point_summary
        payload["evidence"] = evidence_payload
        return payload

    def _attach_opportunity_reasons(self, rows: list[dict[str, Any]], *, days: int) -> list[dict[str, Any]]:
        product_ids = _extract_product_ids(rows)
        if not product_ids:
            return rows
        query = {
            "measures": [],
            "dimensions": [
                "opportunityScores.productId",
                "opportunityScores.reason",
                "opportunityScores.date",
            ],
            "filters": [
                {"member": "opportunityScores.productId", "operator": "equals", "values": product_ids},
            ],
            "timeDimensions": [self._time_dimension("opportunityScores.date", days)],
            "order": {"opportunityScores.date": "desc"},
            "limit": max(len(product_ids) * 10, 50),
        }
        result = self.cube_client.load(query)
        if not result.ok:
            return rows
        latest_by_product: dict[str, dict[str, Any]] = {}
        for item in _extract_rows(result.payload):
            product_id = str(item.get("opportunityScores.productId") or "")
            if not product_id or product_id in latest_by_product:
                continue
            latest_by_product[product_id] = item

        enriched: list[dict[str, Any]] = []
        for row in rows:
            product_id = str(row.get("opportunityScores.productId") or "")
            latest = latest_by_product.get(product_id, {})
            merged = dict(row)
            if latest.get("opportunityScores.reason"):
                merged["opportunityScores.reason"] = latest["opportunityScores.reason"]
            if latest.get("opportunityScores.date"):
                merged["opportunityScores.latestDate"] = latest["opportunityScores.date"]
            enriched.append(merged)
        return enriched

    def _build_opportunity_score_breakdown(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        if not rows:
            return self.renderer.empty_score_breakdown()
        first = rows[0]
        top_entity = {
            "productId": first.get("opportunityScores.productId"),
            "title": first.get("products.title"),
            "priceBand": first.get("products.priceBand"),
            "score": first.get("opportunityScores.overallOpportunityScoreAvg"),
        }
        components = [
            {
                "name": "overall_opportunity_score",
                "label": "机会分数",
                "member": "opportunityScores.overallOpportunityScoreAvg",
                "value": first.get("opportunityScores.overallOpportunityScoreAvg"),
            },
            {
                "name": "demand_score",
                "label": "需求强度",
                "member": "opportunityScores.demandScoreAvg",
                "value": first.get("opportunityScores.demandScoreAvg"),
            },
            {
                "name": "pain_score",
                "label": "痛点强度",
                "member": "opportunityScores.painScoreAvg",
                "value": first.get("opportunityScores.painScoreAvg"),
            },
            {
                "name": "price_opportunity_score",
                "label": "价格空间",
                "member": "opportunityScores.priceOpportunityScoreAvg",
                "value": first.get("opportunityScores.priceOpportunityScoreAvg"),
            },
            {
                "name": "content_opportunity_score",
                "label": "内容改进空间",
                "member": "opportunityScores.contentOpportunityScoreAvg",
                "value": first.get("opportunityScores.contentOpportunityScoreAvg"),
            },
            {
                "name": "competition_score",
                "label": "竞争强度",
                "member": "opportunityScores.competitionScoreAvg",
                "value": first.get("opportunityScores.competitionScoreAvg"),
            },
        ]
        return {
            "attached": True,
            "scoreType": "opportunity_scores",
            "topEntity": top_entity,
            "topReason": first.get("opportunityScores.reason"),
            "components": components,
        }

    def _attach_quality_risk_reasons(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        enriched: list[dict[str, Any]] = []
        for row in rows:
            merged = dict(row)
            reasons: list[str] = []
            negative_delta = _to_float_or_none(row.get("productDailyMetrics.negativeRateChange30dAvg"))
            avg_rating = _to_float_or_none(row.get("productDailyMetrics.avgRatingAvg"))
            review_velocity = _to_float_or_none(row.get("productDailyMetrics.reviewVelocity30dAvg"))

            if negative_delta is not None and negative_delta >= 0.05:
                reasons.append("近 30 天差评率上升明显")
            elif negative_delta is not None and negative_delta > 0:
                reasons.append("近 30 天差评率持续抬升")

            if avg_rating is not None and avg_rating <= 4.0:
                reasons.append("平均评分已经落到 4.0 以下")
            elif avg_rating is not None and avg_rating <= 4.2:
                reasons.append("平均评分接近风险阈值")

            if review_velocity is not None and review_velocity >= 20:
                reasons.append("评论增长快，风险扩散速度更高")
            elif review_velocity is not None and review_velocity >= 10:
                reasons.append("评论活跃度较高，需要优先跟踪")

            merged["qualityRisk.reason"] = "；".join(reasons) if reasons else "当前风险主要来自质量风险信号的综合抬升"
            enriched.append(merged)
        return enriched

    def _build_quality_risk_score_breakdown(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        if not rows:
            return self.renderer.empty_score_breakdown()
        first = rows[0]
        top_entity = {
            "productId": first.get("productDailyMetrics.productId"),
            "title": first.get("products.title"),
            "priceBand": first.get("products.priceBand"),
            "score": first.get("productDailyMetrics.qualityRiskScoreAvg"),
        }
        components = [
            {
                "name": "quality_risk_score",
                "label": "质量风险分数",
                "member": "productDailyMetrics.qualityRiskScoreAvg",
                "value": first.get("productDailyMetrics.qualityRiskScoreAvg"),
            },
            {
                "name": "negative_rate_change_30d",
                "label": "30天差评率变化",
                "member": "productDailyMetrics.negativeRateChange30dAvg",
                "value": first.get("productDailyMetrics.negativeRateChange30dAvg"),
            },
            {
                "name": "avg_rating",
                "label": "平均评分",
                "member": "productDailyMetrics.avgRatingAvg",
                "value": first.get("productDailyMetrics.avgRatingAvg"),
            },
            {
                "name": "review_velocity_30d",
                "label": "30天评论速度",
                "member": "productDailyMetrics.reviewVelocity30dAvg",
                "value": first.get("productDailyMetrics.reviewVelocity30dAvg"),
            },
        ]
        return {
            "attached": True,
            "scoreType": "quality_risk",
            "topEntity": top_entity,
            "topReason": first.get("qualityRisk.reason"),
            "components": components,
        }

    def _build_model_quality_risk_breakdown(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        if not rows:
            return self.renderer.empty_score_breakdown()
        first = rows[0]
        top_entity = {
            "productId": first.get("modelScores.productId"),
            "title": first.get("products.title"),
            "priceBand": first.get("products.priceBand"),
            "score": first.get("modelScores.riskProbabilityAvg"),
        }
        return {
            "attached": True,
            "scoreType": "quality_risk_model",
            "topEntity": top_entity,
            "topReason": first.get("modelScores.reason"),
            "components": [
                {
                    "name": "risk_probability",
                    "label": "模型风险概率",
                    "member": "modelScores.riskProbabilityAvg",
                    "value": first.get("modelScores.riskProbabilityAvg"),
                },
                {
                    "name": "high_risk_count",
                    "label": "高风险命中数",
                    "member": "modelScores.highRiskCount",
                    "value": first.get("modelScores.highRiskCount"),
                },
            ],
        }

    @staticmethod
    def _summary_for_model_risk_rows(rows: list[dict[str, Any]]) -> str:
        if not rows:
            return "当前模型推理没有返回高风险商品。"
        first = rows[0]
        product = first.get("products.title", first.get("modelScores.productId", "unknown"))
        probability = _format_decimal(first.get("modelScores.riskProbabilityAvg"))
        reason = first.get("modelScores.reason")
        if reason:
            return f"当前模型预测风险最高的商品是 {product}，风险概率约为 {probability}。主要依据：{reason}。"
        return f"当前模型预测风险最高的商品是 {product}，风险概率约为 {probability}。"


def _extract_product_ids(rows: list[dict[str, Any]]) -> list[str]:
    product_ids: list[str] = []
    seen: set[str] = set()
    for row in rows:
        product_id = (
            row.get("modelScores.productId")
            or row.get("opportunityScores.productId")
            or row.get("productDailyMetrics.productId")
            or row.get("reviews.productId")
            or row.get("products.productId")
        )
        if not product_id:
            continue
        product_id_text = str(product_id)
        if product_id_text in seen:
            continue
        seen.add(product_id_text)
        product_ids.append(product_id_text)
    return product_ids


def _to_float_or_none(value: Any) -> float | None:
    try:
        if value in (None, ""):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _format_decimal(value: Any) -> str:
    try:
        return f"{float(value):.2f}"
    except (TypeError, ValueError):
        return "n/a"


def _normalize_category(category: str) -> str:
    normalized = (category or "").strip().lower()
    if normalized in {"beauty", "all beauty"}:
        return "All Beauty"
    return category


def _evidence_strategy_for_intent(intent: str) -> dict[str, Any] | None:
    strategies: dict[str, dict[str, Any]] = {
        "high_quality_risk_products": {
            "name": "negative_risk_evidence",
            "sentiment_label": "negative",
            "high_helpful_only": False,
            "default_days": 180,
        },
        "model_quality_risk_products": {
            "name": "model_negative_risk_evidence",
            "sentiment_label": "negative",
            "high_helpful_only": False,
            "default_days": 180,
        },
        "high_opportunity_signal_products": {
            "name": "negative_gap_evidence",
            "sentiment_label": "negative",
            "high_helpful_only": False,
            "default_days": 180,
        },
        "helpful_negative_reviews_products": {
            "name": "helpful_negative_evidence",
            "sentiment_label": "negative",
            "high_helpful_only": True,
            "default_days": 30,
        },
        "high_negative_rate_products": {
            "name": "negative_rate_evidence",
            "sentiment_label": "negative",
            "high_helpful_only": False,
            "default_days": 30,
        },
        "fast_growth_low_rating_products": {
            "name": "growth_low_rating_evidence",
            "sentiment_label": "negative",
            "high_helpful_only": False,
            "default_days": 90,
        },
    }
    return strategies.get(intent)
