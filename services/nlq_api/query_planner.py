from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import timedelta
from typing import Any

from .config import Settings, settings


SUPPORTED_QUESTIONS = [
    "最近 90 天 Beauty 类目里，哪些价格带评论增长最快？",
    "最近 90 天 Beauty 类目里，哪些价格带既增长快又差评率上升？",
    "最近 90 天 Beauty 类目里，哪些商品的机会信号最高？",
    "最近 90 天 Beauty 类目里，哪些商品的质量风险信号最高？",
    "最近 30 天 Beauty 类目里，哪些商品的高帮助度差评最多？",
    "最近 30 天 Beauty 类目里，哪些商品的已验证购买评论占比最高？",
    "最近 30 天差评率最高的商品有哪些？",
    "最近 90 天评论增长快但评分不高的商品有哪些？",
    "Beauty 类目下不同价格带的评论量和平均评分如何？",
]


@dataclass
class QueryPlan:
    intent: str
    query: dict[str, Any]
    title: str
    assumptions: list[str] = field(default_factory=list)
    post_processing: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class QueryPlanner:
    def __init__(self, app_settings: Settings | None = None, default_limit: int | None = None) -> None:
        self.settings = app_settings or settings
        self.default_limit = default_limit or self.settings.default_limit

    def plan(self, question: str) -> QueryPlan:
        q = question.strip()

        if "价格带" in q and ("评论增长最快" in q or "增长快" in q) and "差评率" in q:
            return QueryPlan(
                intent="growth_and_negative_rate_by_price_band",
                title="价格带增长与差评率联动",
                assumptions=[
                    "Beauty 默认映射到 All Beauty",
                    "最近 90 天按数据集末尾日期 2023-09-09 回看",
                    "差评率当前定义为 rating <= 2",
                ],
                query={
                    "measures": [
                        "productDailyMetrics.reviewVelocity30dAvg",
                        "productDailyMetrics.negativeReviewRateAvg",
                        "productDailyMetrics.negativeRateChange30dAvg",
                    ],
                    "dimensions": ["products.priceBand"],
                    "timeDimensions": [self._last_n_days("productDailyMetrics.date", 90)],
                    "filters": [self._beauty_filter("products.category")],
                    "order": {"productDailyMetrics.reviewVelocity30dAvg": "desc"},
                    "limit": self.default_limit,
                },
            )

        if "价格带" in q and "评论增长最快" in q:
            return QueryPlan(
                intent="growth_by_price_band",
                title="价格带评论增长趋势",
                assumptions=[
                    "Beauty 默认映射到 All Beauty",
                    "最近 90 天按数据集末尾日期 2023-09-09 回看",
                ],
                query={
                    "measures": [
                        "productDailyMetrics.reviewVelocity30dAvg",
                        "productDailyMetrics.reviewCountSum",
                    ],
                    "dimensions": ["products.priceBand"],
                    "timeDimensions": [self._last_n_days("productDailyMetrics.date", 90)],
                    "filters": [self._beauty_filter("products.category")],
                    "order": {"productDailyMetrics.reviewVelocity30dAvg": "desc"},
                    "limit": self.default_limit,
                },
            )

        if "机会信号" in q:
            return QueryPlan(
                intent="high_opportunity_signal_products",
                title="机会信号最高的商品",
                assumptions=[
                    "Beauty 默认映射到 All Beauty",
                    "机会信号当前来自规则版 opportunity scores 表，还不是训练后的最终业务分数",
                    "最近 90 天按数据集末尾日期 2023-09-09 回看",
                ],
                query={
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
                        "products.priceBand",
                    ],
                    "timeDimensions": [self._last_n_days("opportunityScores.date", 90)],
                    "filters": [self._beauty_filter("products.category")],
                    "segments": ["opportunityScores.highPotential"],
                    "order": {"opportunityScores.overallOpportunityScoreAvg": "desc"},
                    "limit": self.default_limit,
                },
            )

        if "质量风险" in q:
            return QueryPlan(
                intent="high_quality_risk_products",
                title="质量风险信号最高的商品",
                assumptions=[
                    "Beauty 默认映射到 All Beauty",
                    "质量风险信号是当前 Cube 语义层里的启发式派生指标，不是最终业务真值",
                    "最近 90 天按数据集末尾日期 2023-09-09 回看",
                ],
                query={
                    "measures": [
                        "productDailyMetrics.qualityRiskScoreAvg",
                        "productDailyMetrics.negativeRateChange30dAvg",
                        "productDailyMetrics.avgRatingAvg",
                        "productDailyMetrics.reviewVelocity30dAvg",
                    ],
                    "dimensions": [
                        "productDailyMetrics.productId",
                        "products.title",
                        "products.priceBand",
                    ],
                    "timeDimensions": [self._last_n_days("productDailyMetrics.date", 90)],
                    "filters": [self._beauty_filter("products.category")],
                    "segments": ["productDailyMetrics.risingNegativeRate"],
                    "order": {"productDailyMetrics.qualityRiskScoreAvg": "desc"},
                    "limit": self.default_limit,
                },
            )

        if "高帮助度" in q and "差评" in q:
            return QueryPlan(
                intent="helpful_negative_reviews_products",
                title="高帮助度差评聚集商品",
                assumptions=[
                    "差评当前定义为 rating <= 2",
                    "高帮助度评论当前定义为 helpful_votes >= 5",
                    "最近 30 天按数据集末尾日期 2023-09-09 回看",
                ],
                query={
                    "measures": [
                        "reviews.reviewCount",
                        "reviews.helpfulVoteTotal",
                    ],
                    "dimensions": [
                        "products.productId",
                        "products.title",
                        "products.priceBand",
                    ],
                    "timeDimensions": [self._last_n_days("reviews.reviewDate", 30)],
                    "filters": [self._beauty_filter("products.category")],
                    "segments": ["reviews.negativeReviews", "reviews.helpfulReviews"],
                    "order": {"reviews.helpfulVoteTotal": "desc"},
                    "limit": self.default_limit,
                },
            )

        if "已验证购买" in q and "占比" in q:
            return QueryPlan(
                intent="highest_verified_review_rate_products",
                title="已验证购买评论占比最高的商品",
                assumptions=[
                    "Beauty 默认映射到 All Beauty",
                    "已验证购买占比 = verified review count / total review count",
                    "最近 30 天按数据集末尾日期 2023-09-09 回看",
                ],
                query={
                    "measures": [
                        "reviews.verifiedReviewRate",
                        "reviews.reviewCount",
                    ],
                    "dimensions": [
                        "products.productId",
                        "products.title",
                        "products.priceBand",
                    ],
                    "timeDimensions": [self._last_n_days("reviews.reviewDate", 30)],
                    "filters": [self._beauty_filter("products.category")],
                    "order": {"reviews.verifiedReviewRate": "desc"},
                    "limit": self.default_limit,
                },
                post_processing=["结果优先观察评论量不少于 5 的商品。"],
            )

        if "差评率最高" in q:
            return QueryPlan(
                intent="high_negative_rate_products",
                title="差评率最高的商品",
                assumptions=[
                    "差评当前定义为 rating <= 2",
                    "最近 30 天按数据集末尾日期 2023-09-09 回看",
                ],
                query={
                    "measures": [
                        "productDailyMetrics.negativeReviewRateAvg",
                        "productDailyMetrics.reviewCountSum",
                    ],
                    "dimensions": [
                        "productDailyMetrics.productId",
                        "products.title",
                    ],
                    "timeDimensions": [self._last_n_days("productDailyMetrics.date", 30)],
                    "filters": [self._beauty_filter("products.category")],
                    "order": {"productDailyMetrics.negativeReviewRateAvg": "desc"},
                    "limit": self.default_limit,
                },
            )

        if "评分不高" in q and "评论增长快" in q:
            return QueryPlan(
                intent="fast_growth_low_rating_products",
                title="评论增长快但评分不高的商品",
                assumptions=[
                    "Beauty 默认映射到 All Beauty",
                    "最近 90 天按数据集末尾日期 2023-09-09 回看",
                ],
                post_processing=["执行后优先保留 avgRatingAvg <= 4.0 的商品。"],
                query={
                    "measures": [
                        "productDailyMetrics.reviewVelocity30dAvg",
                        "productDailyMetrics.avgRatingAvg",
                    ],
                    "dimensions": [
                        "productDailyMetrics.productId",
                        "products.title",
                        "products.priceBand",
                    ],
                    "timeDimensions": [self._last_n_days("productDailyMetrics.date", 90)],
                    "filters": [self._beauty_filter("products.category")],
                    "order": {"productDailyMetrics.reviewVelocity30dAvg": "desc"},
                    "limit": self.default_limit * 2,
                },
            )

        if "平均评分" in q and "价格带" in q:
            return QueryPlan(
                intent="price_band_rating_summary",
                title="价格带评论量与平均评分概览",
                assumptions=[
                    "Beauty 默认映射到 All Beauty",
                    "最近 90 天按数据集末尾日期 2023-09-09 回看",
                ],
                query={
                    "measures": ["reviews.reviewCount", "reviews.avgRating"],
                    "dimensions": ["products.priceBand"],
                    "timeDimensions": [self._last_n_days("reviews.reviewDate", 90)],
                    "filters": [self._beauty_filter("products.category")],
                    "order": {"reviews.reviewCount": "desc"},
                    "limit": self.default_limit,
                },
            )

        raise ValueError(
            "当前版本只支持受控示例问句。可用示例包括：\n- " + "\n- ".join(SUPPORTED_QUESTIONS)
        )

    @staticmethod
    def _beauty_filter(member: str) -> dict[str, Any]:
        return {"member": member, "operator": "equals", "values": ["All Beauty"]}

    def _last_n_days(self, dimension: str, days: int) -> dict[str, Any]:
        end = self.settings.dataset_anchor_date
        start = end - timedelta(days=days - 1)
        return {
            "dimension": dimension,
            "dateRange": [start.isoformat(), end.isoformat()],
        }
