from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import psycopg
import yaml
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .agent_tools import AgentToolService
from .answer_renderer import AnswerRenderer
from .config import settings
from .cube_client import CubeClient
from .evidence_service import EvidenceService
from .feature_service import FeatureService
from .query_planner import QueryPlanner, SUPPORTED_QUESTIONS


app = FastAPI(title="CubeDemo NLQ API", version="0.5.0")
planner = QueryPlanner()
renderer = AnswerRenderer()
cube_client = CubeClient()
evidence_service = EvidenceService()
feature_service = FeatureService(cube_client=cube_client)
agent_tool_service = AgentToolService(
    cube_client=cube_client,
    evidence_service=evidence_service,
    planner=planner,
    renderer=renderer,
)
ROOT = Path(__file__).resolve().parents[2]
CUBE_MODEL_DIR = ROOT / "cube" / "model"

HOME_QUESTION_GROUPS = [
    {
        "title": "基础指标问数",
        "description": "直接展示统一语义层里的核心指标和高频聚合问题。",
        "items": [
            {
                "label": "哪些价格带评论增长最快？",
                "question": "最近 90 天 Beauty 类目里，哪些价格带评论增长最快？",
                "tags": ["metric", "pre-aggregation candidate"],
            },
            {
                "label": "哪些价格带既增长快又差评率上升？",
                "question": "最近 90 天 Beauty 类目里，哪些价格带既增长快又差评率上升？",
                "tags": ["metric", "pre-aggregation candidate"],
            },
            {
                "label": "哪些商品的已验证购买评论占比最高？",
                "question": "最近 30 天 Beauty 类目里，哪些商品的已验证购买评论占比最高？",
                "tags": ["metric"],
            },
        ],
    },
    {
        "title": "Segment 驱动问数",
        "description": "让问题直接命中语义层里的可复用过滤切片，而不是在 NLQ 层临时拼条件。",
        "items": [
            {
                "label": "哪些商品的高帮助度差评最多？",
                "question": "最近 30 天 Beauty 类目里，哪些商品的高帮助度差评最多？",
                "tags": ["metric", "segment"],
            },
        ],
    },
    {
        "title": "信号指标问数",
        "description": "用 Cube 中定义好的派生信号指标承载更接近智能体决策的问题。",
        "items": [
            {
                "label": "哪些商品的机会信号最高？",
                "question": "最近 90 天 Beauty 类目里，哪些商品的机会信号最高？",
                "tags": ["signal", "segment", "pre-aggregation candidate"],
            },
            {
                "label": "哪些商品的质量风险信号最高？",
                "question": "最近 90 天 Beauty 类目里，哪些商品的质量风险信号最高？",
                "tags": ["signal", "segment", "pre-aggregation candidate"],
            },
        ],
    },
]

SEMANTIC_MEMBER_METADATA: dict[str, dict[str, Any]] = {
    "products.count": {
        "label": "商品数",
        "aliases": ["商品数量", "商品个数"],
        "hint": "商品记录数量",
        "slot": "metric",
        "priority": 1,
    },
    "products.productId": {
        "label": "商品ID",
        "aliases": ["product id", "产品id"],
        "hint": "商品标识",
        "slot": "entity_id",
    },
    "products.asin": {
        "label": "ASIN",
        "aliases": ["asin码"],
        "hint": "亚马逊商品 ASIN",
        "slot": "entity_id",
    },
    "products.title": {
        "label": "商品",
        "aliases": ["商品名称", "产品", "单品"],
        "hint": "按商品粒度查看",
        "slot": "grain",
        "priority": 3,
    },
    "products.brand": {
        "label": "品牌",
        "aliases": ["牌子"],
        "hint": "按品牌查看",
        "slot": "group",
        "priority": 2,
    },
    "products.category": {
        "label": "Beauty 类目",
        "aliases": ["类目", "All Beauty", "Beauty"],
        "hint": "当前默认映射到 All Beauty",
        "slot": "scope",
        "priority": 4,
    },
    "products.mainCategory": {
        "label": "主类目",
        "aliases": ["大类目"],
        "hint": "商品主类目",
        "slot": "scope",
        "priority": 1,
    },
    "products.price": {
        "label": "价格",
        "aliases": ["售价", "客单价"],
        "hint": "商品价格",
        "slot": "group",
        "priority": 2,
    },
    "products.priceBand": {
        "label": "价格带",
        "aliases": ["价位带", "价格区间"],
        "hint": "按价格区间聚合",
        "slot": "grain",
        "priority": 4,
    },
    "reviews.reviewCount": {
        "label": "评论条数",
        "aliases": ["评论数", "评论数量"],
        "hint": "评论事实表计数",
        "slot": "metric",
        "priority": 2,
    },
    "reviews.avgRating": {
        "label": "评论平均评分",
        "aliases": ["平均评分", "评论评分"],
        "hint": "评论表评分均值",
        "slot": "metric",
        "priority": 2,
    },
    "reviews.negativeReviewCount": {
        "label": "差评条数",
        "aliases": ["差评数", "负评数"],
        "hint": "rating <= 2 的评论数量",
        "slot": "metric",
        "priority": 2,
    },
    "reviews.negativeReviewRate": {
        "label": "评论差评率",
        "aliases": ["差评率", "负评率"],
        "hint": "评论表差评率",
        "slot": "metric",
        "priority": 2,
    },
    "reviews.verifiedReviewCount": {
        "label": "已验证购买评论数",
        "aliases": ["已验证评论数"],
        "hint": "verified purchase 评论数量",
        "slot": "metric",
        "priority": 2,
    },
    "reviews.verifiedReviewRate": {
        "label": "已验证购买评论占比",
        "aliases": ["已验证购买占比", "验证购买占比"],
        "hint": "verified purchase 评论占比",
        "slot": "metric",
        "priority": 5,
    },
    "reviews.helpfulVoteTotal": {
        "label": "高帮助度票数",
        "aliases": ["helpful vote", "帮助度", "高帮助度差评"],
        "hint": "帮助度票数总和",
        "slot": "metric",
        "priority": 4,
    },
    "reviews.reviewId": {
        "label": "评论ID",
        "aliases": ["review id"],
        "hint": "评论标识",
        "slot": "entity_id",
    },
    "reviews.productId": {
        "label": "评论所属商品ID",
        "aliases": ["评论商品id"],
        "hint": "评论关联商品",
        "slot": "entity_id",
    },
    "reviews.reviewTitle": {
        "label": "评论标题",
        "aliases": ["标题"],
        "hint": "评论标题文本",
        "slot": "content",
        "priority": 1,
    },
    "reviews.reviewText": {
        "label": "评论正文",
        "aliases": ["评论内容", "评论文本"],
        "hint": "评论正文文本",
        "slot": "content",
        "priority": 1,
    },
    "reviews.verifiedPurchase": {
        "label": "已验证购买",
        "aliases": ["verified purchase"],
        "hint": "是否已验证购买",
        "slot": "group",
        "priority": 2,
    },
    "reviews.reviewDate": {
        "label": "评论日期",
        "aliases": ["评论时间", "评论日期范围"],
        "hint": "评论发生日期",
        "slot": "time",
        "priority": 2,
    },
    "productDailyMetrics.reviewCountSum": {
        "label": "日评论数",
        "aliases": ["评论数", "评论总数"],
        "hint": "按日聚合后的评论数",
        "slot": "metric",
        "priority": 3,
    },
    "productDailyMetrics.avgRatingAvg": {
        "label": "日均评分",
        "aliases": ["平均评分", "评分均值"],
        "hint": "按日聚合后的平均评分",
        "slot": "metric",
        "priority": 3,
    },
    "productDailyMetrics.negativeReviewCountSum": {
        "label": "日差评数",
        "aliases": ["差评数", "负评数"],
        "hint": "按日聚合后的差评数",
        "slot": "metric",
        "priority": 3,
    },
    "productDailyMetrics.negativeReviewRateAvg": {
        "label": "日差评率",
        "aliases": ["差评率", "负评率"],
        "hint": "按日聚合后的差评率",
        "slot": "metric",
        "priority": 3,
    },
    "productDailyMetrics.reviewVelocity7dAvg": {
        "label": "7天评论增速",
        "aliases": ["7天增长", "7日评论增速"],
        "hint": "7 天评论速度均值",
        "slot": "metric",
        "priority": 3,
    },
    "productDailyMetrics.reviewVelocity30dAvg": {
        "label": "评论增长最快",
        "aliases": ["增长最快", "评论增长", "评论增速", "30天评论增速"],
        "hint": "30 天评论增速均值",
        "slot": "metric",
        "priority": 6,
    },
    "productDailyMetrics.ratingChange30dAvg": {
        "label": "30天评分变化",
        "aliases": ["评分变化", "评分下滑", "评分上升"],
        "hint": "30 天评分变化",
        "slot": "metric",
        "priority": 3,
    },
    "productDailyMetrics.negativeRateChange30dAvg": {
        "label": "差评率上升",
        "aliases": ["差评率增长", "差评率抬升", "差评率变化"],
        "hint": "30 天差评率变化",
        "slot": "metric",
        "priority": 5,
    },
    "productDailyMetrics.qualityRiskScoreAvg": {
        "label": "质量风险信号",
        "aliases": ["质量风险", "风险信号"],
        "hint": "差评率与评分恶化信号",
        "slot": "metric",
        "priority": 6,
    },
    "productDailyMetrics.opportunitySignalScoreAvg": {
        "label": "机会信号",
        "aliases": ["机会分数", "机会指标"],
        "hint": "增长与口碑综合信号",
        "slot": "metric",
        "priority": 6,
    },
    "opportunityScores.overallOpportunityScoreAvg": {
        "label": "机会分数",
        "aliases": ["机会信号", "机会指标"],
        "hint": "规则版机会分数均值",
        "slot": "metric",
        "priority": 6,
    },
    "opportunityScores.demandScoreAvg": {
        "label": "需求强度",
        "aliases": ["需求分数", "增长需求"],
        "hint": "由评论增长速度派生",
        "slot": "metric",
        "priority": 4,
    },
    "opportunityScores.painScoreAvg": {
        "label": "痛点强度",
        "aliases": ["痛点分数", "负向痛点"],
        "hint": "由负向评论洞察派生",
        "slot": "metric",
        "priority": 5,
    },
    "opportunityScores.competitionScoreAvg": {
        "label": "竞争强度",
        "aliases": ["竞争分数", "竞争度"],
        "hint": "当前以 rating_number 为近似代理",
        "slot": "metric",
        "priority": 4,
    },
    "opportunityScores.productId": {
        "label": "机会分数商品ID",
        "aliases": ["机会商品id"],
        "hint": "机会分数关联商品",
        "slot": "entity_id",
    },
    "opportunityScores.date": {
        "label": "机会分数日期",
        "aliases": ["机会日期"],
        "hint": "机会分数对应日期",
        "slot": "time",
        "priority": 3,
    },
    "opportunityScores.reason": {
        "label": "机会理由",
        "aliases": ["判断理由", "机会说明"],
        "hint": "规则版机会分数的解释文本",
        "slot": "content",
        "priority": 3,
    },
    "modelScores.riskProbabilityAvg": {
        "label": "模型风险概率",
        "aliases": ["模型风险", "模型分数", "预测风险"],
        "hint": "LightGBM 预测的未来 30 天风险概率",
        "slot": "metric",
        "priority": 6,
    },
    "modelScores.highRiskCount": {
        "label": "模型高风险命中数",
        "aliases": ["高风险命中", "模型命中数"],
        "hint": "模型预测为高风险的命中数",
        "slot": "metric",
        "priority": 4,
    },
    "modelScores.productId": {
        "label": "模型分数商品ID",
        "aliases": ["模型商品id"],
        "hint": "模型分数关联商品",
        "slot": "entity_id",
    },
    "modelScores.anchorDate": {
        "label": "模型锚点日期",
        "aliases": ["预测日期", "模型日期"],
        "hint": "模型推理对应的 anchor date",
        "slot": "time",
        "priority": 3,
    },
    "modelScores.reason": {
        "label": "模型风险理由",
        "aliases": ["模型解释", "模型理由"],
        "hint": "模型风险结果的解释文本",
        "slot": "content",
        "priority": 3,
    },
    "productDailyMetrics.rowId": {
        "label": "日指标行ID",
        "aliases": ["row id"],
        "hint": "日指标行标识",
        "slot": "entity_id",
        "expose": False,
    },
    "productDailyMetrics.productId": {
        "label": "日指标商品ID",
        "aliases": ["日商品id"],
        "hint": "日指标关联商品",
        "slot": "entity_id",
    },
    "productDailyMetrics.date": {
        "label": "日期",
        "aliases": ["统计日期", "时间"],
        "hint": "日指标日期",
        "slot": "time",
        "priority": 3,
    },
}


def _cube_member_key(cube_name: str, member_name: str) -> str:
    return f"{cube_name}.{member_name}"


def _fallback_member_label(member_name: str) -> str:
    parts: list[str] = []
    token = ""
    for char in str(member_name or ""):
        if char.isupper() and token:
            parts.append(token)
            token = char
        else:
            token += char
    if token:
        parts.append(token)
    return " ".join(parts) if parts else str(member_name or "")


def _build_home_semantic_catalog() -> dict[str, list[dict[str, Any]]]:
    catalog: dict[str, list[dict[str, Any]]] = {"metrics": [], "dimensions": []}
    for model in _load_cube_models():
        cube_name = str(model["name"])
        for measure in model["measures"]:
            member_name = str(measure.get("name") or "").strip()
            if not member_name:
                continue
            member_key = _cube_member_key(cube_name, member_name)
            meta = SEMANTIC_MEMBER_METADATA.get(member_key, {})
            if meta.get("expose") is False:
                continue
            catalog["metrics"].append(
                {
                    "id": member_key,
                    "label": str(meta.get("label") or _fallback_member_label(member_name)),
                    "aliases": list(meta.get("aliases") or []),
                    "member": member_key,
                    "hint": str(meta.get("hint") or member_key),
                    "slot": str(meta.get("slot") or "metric"),
                    "priority": int(meta.get("priority") or 0),
                }
            )
        for dimension in model["dimensions"]:
            member_name = str(dimension.get("name") or "").strip()
            if not member_name:
                continue
            member_key = _cube_member_key(cube_name, member_name)
            meta = SEMANTIC_MEMBER_METADATA.get(member_key, {})
            if meta.get("expose") is False:
                continue
            catalog["dimensions"].append(
                {
                    "id": member_key,
                    "label": str(meta.get("label") or _fallback_member_label(member_name)),
                    "aliases": list(meta.get("aliases") or []),
                    "member": member_key,
                    "hint": str(meta.get("hint") or member_key),
                    "slot": str(meta.get("slot") or "dimension"),
                    "priority": int(meta.get("priority") or 0),
                }
            )
    return catalog


class AskRequest(BaseModel):
    question: str
    execute: bool = False


class SupportingReviewRequest(BaseModel):
    product_ids: list[str] = Field(default_factory=list)
    sentiment_label: str | None = "negative"
    aspect: str | None = None
    pain_point: str | None = None
    days: int = 180
    limit: int = 8
    high_helpful_only: bool = False


class AskMetricToolRequest(BaseModel):
    question: str
    include_evidence: bool = True
    evidence_limit: int = 6


class RankedProductsToolRequest(BaseModel):
    category: str = "All Beauty"
    days: int = 90
    limit: int = 5
    include_evidence: bool = True


class ModelRiskToolRequest(BaseModel):
    category: str = "All Beauty"
    limit: int = 5
    include_evidence: bool = True


class TrainingFeaturesRequest(BaseModel):
    category: str = "All Beauty"
    days: int = 90
    limit: int = 200


def _extract_rows(payload: dict[str, Any]) -> list[dict[str, Any]]:
    if "data" in payload and isinstance(payload["data"], list):
        return payload["data"]
    results = payload.get("results")
    if isinstance(results, list) and results:
        return results[0].get("data", [])
    return []


def _parse_sql_table(sql_table: str) -> tuple[str, str]:
    normalized = str(sql_table or "").strip().replace('"', "")
    if "." in normalized:
        schema_name, table_name = normalized.split(".", 1)
        return schema_name, table_name
    return "public", normalized


def _last_n_days_range(days: int) -> list[str]:
    end = settings.dataset_anchor_date
    start = end.fromordinal(end.toordinal() - (days - 1))
    return [start.isoformat(), end.isoformat()]


def _load_cube_models() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for path in sorted(CUBE_MODEL_DIR.glob("*.yml")):
        raw_text = path.read_text(encoding="utf-8")
        parsed = yaml.safe_load(raw_text) or {}
        cubes = parsed.get("cubes", [])
        for cube in cubes:
            schema_name, table_name = _parse_sql_table(str(cube.get("sql_table", "")))
            items.append(
                {
                    "file_name": path.name,
                    "name": cube.get("name", ""),
                    "sql_table": cube.get("sql_table", ""),
                    "table_schema": schema_name,
                    "table_name": table_name,
                    "joins": cube.get("joins", []) or [],
                    "measures": cube.get("measures", []) or [],
                    "dimensions": cube.get("dimensions", []) or [],
                    "segments": cube.get("segments", []) or [],
                    "pre_aggregations": cube.get("pre_aggregations", []) or [],
                    "raw_text": raw_text,
                }
            )
    return items


def _cube_model_map() -> dict[str, dict[str, Any]]:
    return {str(item["name"]): item for item in _load_cube_models()}


def _cube_preview_query(cube_name: str) -> dict[str, Any]:
    if cube_name == "products":
        return {
            "measures": ["products.count"],
            "dimensions": [
                "products.productId",
                "products.title",
                "products.category",
                "products.priceBand",
            ],
            "filters": [
                {
                    "member": "products.category",
                    "operator": "equals",
                    "values": ["All Beauty"],
                }
            ],
            "order": {"products.title": "asc"},
            "limit": 40,
        }

    if cube_name == "reviews":
        return {
            "measures": [
                "reviews.reviewCount",
                "reviews.helpfulVoteTotal",
            ],
            "dimensions": [
                "products.title",
                "products.priceBand",
                "reviews.reviewDate",
            ],
            "filters": [
                {
                    "member": "products.category",
                    "operator": "equals",
                    "values": ["All Beauty"],
                }
            ],
            "segments": ["reviews.verifiedReviews"],
            "timeDimensions": [
                {
                    "dimension": "reviews.reviewDate",
                    "dateRange": _last_n_days_range(7),
                }
            ],
            "order": {"reviews.reviewDate": "desc"},
            "limit": 10,
        }

    if cube_name == "productDailyMetrics":
        return {
            "measures": [
                "productDailyMetrics.opportunitySignalScoreAvg",
                "productDailyMetrics.qualityRiskScoreAvg",
                "productDailyMetrics.reviewVelocity30dAvg",
            ],
            "dimensions": [
                "productDailyMetrics.productId",
                "products.title",
                "productDailyMetrics.date",
            ],
            "filters": [
                {
                    "member": "products.category",
                    "operator": "equals",
                    "values": ["All Beauty"],
                }
            ],
            "timeDimensions": [
                {
                    "dimension": "productDailyMetrics.date",
                    "dateRange": _last_n_days_range(7),
                }
            ],
            "order": {"productDailyMetrics.date": "desc"},
            "limit": 10,
        }

    if cube_name == "reviewInsights":
        return {
            "measures": [
                "reviewInsights.insightCount",
                "reviewInsights.highHelpfulInsightCount",
            ],
            "dimensions": [
                "products.title",
                "reviewInsights.aspect",
                "reviewInsights.painPoint",
                "reviewInsights.reviewDate",
            ],
            "filters": [
                {
                    "member": "products.category",
                    "operator": "equals",
                    "values": ["All Beauty"],
                }
            ],
            "segments": ["reviewInsights.negativeEvidence"],
            "timeDimensions": [
                {
                    "dimension": "reviewInsights.reviewDate",
                    "dateRange": _last_n_days_range(180),
                }
            ],
            "order": {"reviewInsights.highHelpfulInsightCount": "desc"},
            "limit": 10,
        }

    if cube_name == "opportunityScores":
        return {
            "measures": [
                "opportunityScores.overallOpportunityScoreAvg",
                "opportunityScores.demandScoreAvg",
                "opportunityScores.painScoreAvg",
            ],
            "dimensions": [
                "opportunityScores.productId",
                "products.title",
                "opportunityScores.date",
            ],
            "filters": [
                {
                    "member": "products.category",
                    "operator": "equals",
                    "values": ["All Beauty"],
                }
            ],
            "timeDimensions": [
                {
                    "dimension": "opportunityScores.date",
                    "dateRange": _last_n_days_range(7),
                }
            ],
            "order": {"opportunityScores.date": "desc"},
            "limit": 10,
        }

    if cube_name == "modelScores":
        anchor = settings.dataset_anchor_date.isoformat()
        return {
            "measures": [
                "modelScores.riskProbabilityAvg",
                "modelScores.highRiskCount",
            ],
            "dimensions": [
                "modelScores.productId",
                "products.title",
                "modelScores.reason",
            ],
            "filters": [
                {
                    "member": "products.category",
                    "operator": "equals",
                    "values": ["All Beauty"],
                }
            ],
            "segments": ["modelScores.highRisk"],
            "timeDimensions": [
                {
                    "dimension": "modelScores.anchorDate",
                    "dateRange": [anchor, anchor],
                }
            ],
            "order": {"modelScores.riskProbabilityAvg": "desc"},
            "limit": 10,
        }

    return {"measures": [], "dimensions": [], "limit": 0}


def _fetch_physical_schema(schema_name: str, table_name: str) -> list[dict[str, Any]]:
    query = """
        select
            column_name,
            data_type,
            is_nullable,
            ordinal_position
        from information_schema.columns
        where table_schema = %s and table_name = %s
        order by ordinal_position
    """
    with psycopg.connect(
        host=settings.postgres_host,
        port=settings.postgres_port,
        dbname=settings.postgres_db,
        user=settings.postgres_user,
        password=settings.postgres_password,
    ) as conn:
        with conn.cursor() as cur:
            cur.execute(query, (schema_name, table_name))
            rows = cur.fetchall()
    return [
        {
            "column_name": row[0],
            "data_type": row[1],
            "is_nullable": row[2],
            "ordinal_position": row[3],
        }
        for row in rows
    ]


def _clean_preview_rows(cube_name: str, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if cube_name != "products":
        return rows

    cleaned: list[dict[str, Any]] = []
    for row in rows:
        title = str(row.get("products.title") or "").strip()
        if not title:
            continue
        if len(title) <= 2:
            continue
        if all(ch in "&-()._/\\ " for ch in title):
            continue
        cleaned.append(row)
        if len(cleaned) >= 10:
            break

    return cleaned or rows[:10]


def _dashboard_overview_payload() -> dict[str, Any]:
    opportunity = agent_tool_service.find_opportunity_products(category="All Beauty", days=90, limit=8, include_evidence=False)
    risk = agent_tool_service.detect_quality_risk_products(category="All Beauty", days=90, limit=8, include_evidence=False)
    pain_points = evidence_service.fetch_pain_point_summary(days=180, limit=12, sentiment_label="negative")
    helpful_negative_reviews = evidence_service.fetch_supporting_reviews(
        days=180,
        limit=10,
        sentiment_label="negative",
        high_helpful_only=True,
    )
    return {
        "anchorDate": settings.dataset_anchor_date.isoformat(),
        "category": "All Beauty",
        "opportunity": opportunity,
        "risk": risk,
        "painPointSummary": pain_points,
        "helpfulNegativeEvidence": helpful_negative_reviews,
    }


def _render_home_page() -> str:
    item_html: list[str] = []
    for group in HOME_QUESTION_GROUPS:
        for item in group["items"]:
            tag_html = "".join(f"<span class='mini-tag'>{html.escape(tag)}</span>" for tag in item["tags"])
            item_html.append(
                "<button class='question-card' type='button' "
                f"onclick='setQuestion({json.dumps(item['question'], ensure_ascii=False)})'>"
                f"<span class='question-card-title'>{html.escape(item['label'])}</span>"
                f"<span class='question-card-tags'>{tag_html}</span>"
                "</button>"
            )
    badges_html = f"<div class='question-card-grid'>{''.join(item_html)}</div>"
    sample_question = HOME_QUESTION_GROUPS[0]["items"][0]["question"]
    semantic_catalog_json = json.dumps(_build_home_semantic_catalog(), ensure_ascii=False)
    template = """
<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>智能问数系统</title>
  <script src="https://cdn.jsdelivr.net/npm/echarts@5/dist/echarts.min.js"></script>
  <style>
    :root {
      color-scheme: light;
      --bg: #f6f7fb;
      --panel: #ffffff;
      --ink: #111827;
      --muted: #6b7280;
      --line: #dbe1ea;
      --accent: #0f766e;
      --accent-2: #0b5d56;
      --accent-soft: #eef7f5;
      --warn-bg: #fff7e8;
      --warn-line: #f0d7a4;
      --warn-ink: #8a5a13;
      --danger-bg: #fff1f2;
      --danger-line: #fecdd3;
      --danger-ink: #9f1239;
      --code-bg: #0f172a;
      --code-ink: #e5eefc;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
      background: linear-gradient(180deg, #eef4f8 0%, var(--bg) 100%);
      color: var(--ink);
    }
    .shell {
      display: grid;
      grid-template-columns: 240px minmax(0, 1fr);
      min-height: 100vh;
    }
    .sidebar {
      background: #f1f6fa;
      border-right: 1px solid var(--line);
      padding: 24px 18px;
      position: sticky;
      top: 0;
      height: 100vh;
    }
    .brand {
      font-size: 24px;
      font-weight: 700;
      margin-bottom: 8px;
    }
    .subbrand {
      color: var(--muted);
      font-size: 13px;
      line-height: 1.6;
      margin-bottom: 24px;
    }
    .nav {
      display: flex;
      flex-direction: column;
      gap: 10px;
    }
    .nav a {
      display: block;
      padding: 12px 14px;
      border-radius: 12px;
      color: #24404a;
      text-decoration: none;
      border: 1px solid transparent;
      background: transparent;
    }
    .nav a:hover {
      background: #e8f3f1;
      border-color: #d4e8e4;
    }
    .nav a.active {
      background: #dff1ee;
      border-color: #c5e5df;
      color: var(--accent-2);
      font-weight: 600;
    }
    .main { min-width: 0; }
    .wrap {
      max-width: 1380px;
      margin: 40px auto;
      padding: 0 20px 40px;
    }
    .hero, .panel, .card {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 18px;
      box-shadow: 0 10px 30px rgba(15, 23, 42, 0.05);
    }
    .hero {
      padding: 28px;
      margin-bottom: 18px;
    }
    .panel {
      padding: 22px;
      margin-bottom: 18px;
    }
    h1 {
      margin: 0 0 12px;
      font-size: 32px;
      line-height: 1.15;
    }
    h2, h3 { margin: 0; }
    p {
      margin: 0;
      color: var(--muted);
      line-height: 1.6;
    }
    .notice {
      padding: 14px 16px;
      border-radius: 14px;
      background: var(--warn-bg);
      border: 1px solid var(--warn-line);
      color: var(--warn-ink);
      line-height: 1.6;
      font-size: 14px;
      margin-bottom: 14px;
    }
    .label {
      display: block;
      margin-bottom: 8px;
      font-size: 14px;
      color: var(--muted);
    }
    textarea {
      width: 100%;
      min-height: 150px;
      border-radius: 12px;
      border: 1px solid var(--line);
      padding: 16px;
      font: inherit;
      resize: vertical;
      outline: none;
      background: #fcfdff;
    }
    textarea:focus {
      border-color: #8fc4be;
      box-shadow: 0 0 0 4px rgba(15, 118, 110, 0.08);
    }
    .semantic-composer {
      border: 1px solid var(--line);
      border-radius: 16px;
      background: #fcfdff;
      overflow: hidden;
      transition: border-color 0.15s ease, box-shadow 0.15s ease;
    }
    .semantic-composer:focus-within {
      border-color: #8fc4be;
      box-shadow: 0 0 0 4px rgba(15, 118, 110, 0.08);
    }
    .composer-top {
      padding: 14px 16px 12px;
      border-bottom: 1px solid #e5edf4;
      background: linear-gradient(180deg, #f8fbfd 0%, #f4faf8 100%);
    }
    .composer-top-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 12px;
    }
    .composer-top-title {
      font-size: 13px;
      font-weight: 700;
      color: #24404a;
    }
    .composer-top-note {
      font-size: 12px;
      color: var(--muted);
    }
    .composer-lane + .composer-lane {
      margin-top: 10px;
    }
    .composer-lane-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 6px;
    }
    .composer-lane-label {
      font-size: 12px;
      font-weight: 700;
      color: #475569;
      letter-spacing: 0.02em;
    }
    .composer-lane-hint {
      font-size: 12px;
      color: #7b8794;
    }
    .composer-chip-row {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      min-height: 36px;
      align-items: flex-start;
    }
    .semantic-chip-btn,
    .switcher-option {
      border: 1px solid #d7e7e4;
      background: #ffffff;
      color: #24404a;
    }
    .semantic-chip-btn {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      border-radius: 999px;
      padding: 7px 10px;
      font-size: 12px;
      line-height: 1;
    }
    .semantic-chip-btn.metric {
      background: #eef7f5;
      border-color: #cde6e0;
      color: #0b5d56;
    }
    .semantic-chip-btn.dimension {
      background: #f4f7fb;
      border-color: #dbe5f0;
      color: #23415e;
    }
    .semantic-chip-btn.active.metric {
      background: #dff5ee;
      border-color: #9dd8ca;
      box-shadow: 0 0 0 2px rgba(15, 118, 110, 0.08);
    }
    .semantic-chip-btn.active.dimension {
      background: #e8f1fb;
      border-color: #bcd2ec;
      box-shadow: 0 0 0 2px rgba(37, 99, 235, 0.08);
    }
    .semantic-chip-type {
      font-weight: 700;
      opacity: 0.75;
    }
    .semantic-chip-value {
      font-weight: 700;
    }
    .semantic-chip-caret {
      font-size: 11px;
      opacity: 0.7;
    }
    .empty-chip {
      display: inline-flex;
      align-items: center;
      padding: 7px 10px;
      border-radius: 999px;
      background: #ffffff;
      border: 1px dashed #d6dee8;
      color: #8a94a3;
      font-size: 12px;
    }
    .composer-textarea {
      border: 0;
      border-radius: 0;
      min-height: 130px;
      background: transparent;
      box-shadow: none;
    }
    .composer-textarea:focus {
      border-color: transparent;
      box-shadow: none;
    }
    .inline-preview-wrap {
      padding: 0 16px 14px;
    }
    .inline-preview-label {
      font-size: 12px;
      color: #64748b;
      margin-bottom: 8px;
    }
    .inline-preview {
      min-height: 52px;
      border-radius: 12px;
      border: 1px dashed #d8e2eb;
      background: #ffffff;
      padding: 12px 14px;
      font-size: 14px;
      line-height: 1.7;
      color: #334155;
      white-space: pre-wrap;
      word-break: break-word;
    }
    .inline-preview .plain {
      color: #334155;
    }
    .inline-preview .highlight {
      display: inline-flex;
      align-items: center;
      gap: 4px;
      margin: 0 1px;
      padding: 2px 8px;
      border-radius: 999px;
      font-weight: 700;
      border: 1px solid transparent;
      cursor: pointer;
      transition: transform 0.12s ease, box-shadow 0.12s ease, border-color 0.12s ease;
    }
    .inline-preview .highlight.metric {
      background: #e6f7f3;
      border-color: #bfe5dd;
      color: #0b5d56;
    }
    .inline-preview .highlight.dimension {
      background: #edf4fb;
      border-color: #d4e2f1;
      color: #23415e;
    }
    .inline-preview .highlight:hover {
      transform: translateY(-1px);
      box-shadow: 0 6px 14px rgba(15, 23, 42, 0.08);
    }
    .preview-placeholder {
      color: #94a3b8;
    }
    .switcher-panel {
      margin: 0 16px 16px;
      border: 1px solid #dce7ef;
      border-radius: 14px;
      background: #ffffff;
      padding: 14px;
    }
    .switcher-head {
      display: flex;
      align-items: flex-start;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 12px;
    }
    .switcher-title {
      font-size: 14px;
      font-weight: 700;
      color: #0f172a;
      margin-bottom: 4px;
    }
    .switcher-note {
      font-size: 12px;
      color: var(--muted);
      line-height: 1.5;
    }
    .switcher-close {
      padding: 6px 10px;
      border-radius: 999px;
      background: #f8fafc;
      border: 1px solid #e2e8f0;
      color: #475569;
      font-size: 12px;
    }
    .switcher-options {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 8px;
    }
    .switcher-option {
      display: flex;
      flex-direction: column;
      align-items: flex-start;
      gap: 4px;
      width: 100%;
      text-align: left;
      padding: 12px;
      border-radius: 12px;
    }
    .switcher-option.active {
      background: #eef7f5;
      border-color: #cde6e0;
      color: #0b5d56;
      font-weight: 600;
    }
    .switcher-option-label {
      font-size: 13px;
      font-weight: 700;
    }
    .switcher-option-meta {
      font-size: 12px;
      color: #64748b;
      line-height: 1.5;
    }
    .row {
      display: flex;
      gap: 12px;
      align-items: center;
      margin-top: 14px;
      flex-wrap: wrap;
    }
    button {
      border: 0;
      border-radius: 12px;
      background: var(--accent);
      color: white;
      padding: 12px 18px;
      font: inherit;
      cursor: pointer;
      transition: background 0.15s ease;
    }
    button:hover { background: var(--accent-2); }
    .secondary {
      background: white;
      color: var(--ink);
      border: 1px solid var(--line);
    }
    .secondary:hover { background: #f9fafb; }
      .question-card-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 10px;
        margin-bottom: 10px;
      }
      .question-card {
        display: flex;
        flex-direction: column;
        align-items: flex-start;
        gap: 6px;
        width: 100%;
        min-width: 0;
        max-width: none;
        flex: none;
        text-align: left;
        padding: 11px 12px 10px;
        border-radius: 12px;
        border: 1px solid #d6ebe8;
        background: linear-gradient(180deg, #f8fffd 0%, #f3fbf9 100%);
        color: #0b5d56;
        cursor: pointer;
      transition: transform 0.12s ease, box-shadow 0.12s ease, border-color 0.12s ease;
    }
    .question-card:hover {
      transform: translateY(-1px);
      border-color: #b7ddd6;
      box-shadow: 0 8px 18px rgba(15, 118, 110, 0.08);
    }
      .question-card-title {
        font-size: 15px;
        font-weight: 700;
        line-height: 1.4;
      }
    .question-card-tags {
      display: flex;
      flex-wrap: wrap;
      gap: 5px;
    }
      .mini-tag {
        display: inline-flex;
        align-items: center;
        padding: 2px 6px;
      border-radius: 999px;
      background: #ffffff;
      border: 1px solid #d8ebe6;
      color: #35635b;
        font-size: 9px;
        line-height: 1;
      }
      @media (max-width: 1180px) {
        .question-card-grid {
          grid-template-columns: repeat(2, minmax(0, 1fr));
        }
      }
      @media (max-width: 760px) {
        .question-card-grid {
          grid-template-columns: 1fr;
        }
      }
    .caption {
      margin-bottom: 14px;
      color: var(--muted);
      font-size: 14px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
    }
    .latency {
      color: var(--accent-2);
      font-size: 13px;
      font-variant-numeric: tabular-nums;
    }
    .result-stack {
      display: flex;
      flex-direction: column;
      gap: 14px;
      min-height: 560px;
    }
    .placeholder {
      display: flex;
      align-items: center;
      justify-content: center;
      min-height: 240px;
      border: 1px dashed var(--line);
      border-radius: 16px;
      color: var(--muted);
      background: #fbfcfe;
      text-align: center;
      padding: 24px;
    }
    .card { padding: 18px; }
    .summary-card {
      background: linear-gradient(135deg, #f0fdfa 0%, #f8fafc 100%);
      border-color: #d4f0ea;
    }
    .summary-title {
      font-size: 22px;
      font-weight: 700;
      margin-bottom: 8px;
    }
    .summary-text {
      color: #29434e;
      line-height: 1.7;
    }
    .meta-row {
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      margin-top: 14px;
    }
    .chip {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 7px 10px;
      border-radius: 999px;
      background: #f8fafc;
      border: 1px solid #e5e7eb;
      color: #334155;
      font-size: 13px;
    }
    .chip strong { color: #0f172a; }
    .section-title {
      font-size: 16px;
      font-weight: 700;
      margin-bottom: 12px;
    }
    .list {
      margin: 0;
      padding-left: 20px;
      color: #334155;
      line-height: 1.7;
    }
    .chart-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 12px;
    }
    .chart-actions {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
    }
    .chart-toggle {
      border: 1px solid #d6ebe8;
      background: #f8fafc;
      color: #24404a;
      border-radius: 999px;
      padding: 6px 10px;
      font-size: 12px;
      line-height: 1;
      cursor: pointer;
    }
    .chart-toggle:hover {
      border-color: #8fc4be;
      color: #0b5d56;
    }
    .chart-toggle.active {
      background: #dff1ee;
      border-color: #c5e5df;
      color: #0b5d56;
      font-weight: 600;
    }
    .chart-box {
      height: 360px;
      width: 100%;
    }
    .table-wrap {
      overflow: auto;
      border: 1px solid #e5e7eb;
      border-radius: 14px;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      min-width: 720px;
      font-size: 14px;
      table-layout: fixed;
    }
    thead { background: #f8fafc; }
    th, td {
      padding: 12px 14px;
      border-bottom: 1px solid #e5e7eb;
      text-align: left;
      vertical-align: top;
    }
    tbody tr:hover { background: #fafdfd; }
    .num {
      text-align: right;
      font-variant-numeric: tabular-nums;
    }
    .truncate-col {
      max-width: 0;
    }
    .truncate-text {
      display: block;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }
    .code-block,
    .raw-output {
      margin: 0;
      white-space: pre-wrap;
      word-break: break-word;
      background: var(--code-bg);
      color: var(--code-ink);
      border-radius: 14px;
      padding: 16px;
      overflow: auto;
      font-size: 13px;
      line-height: 1.6;
    }
    .raw-details {
      border-top: 1px solid #e6ebf2;
      padding-top: 12px;
    }
    .raw-details summary {
      cursor: pointer;
      list-style: none;
      font-weight: 600;
      color: #24404a;
      user-select: none;
      margin-bottom: 12px;
    }
    .raw-details summary::-webkit-details-marker { display: none; }
    .raw-details summary::before {
      content: "▸";
      display: inline-block;
      margin-right: 8px;
      color: var(--accent-2);
      transition: transform 0.15s ease;
    }
    .raw-details[open] summary::before { transform: rotate(90deg); }
    .error-card {
      background: var(--danger-bg);
      border-color: var(--danger-line);
      color: var(--danger-ink);
    }
    .muted {
      color: var(--muted);
      font-size: 14px;
      line-height: 1.6;
    }
    @media (max-width: 860px) {
      .shell { grid-template-columns: 1fr; }
      .sidebar {
        position: static;
        height: auto;
        border-right: 0;
        border-bottom: 1px solid var(--line);
      }
      h1 { font-size: 24px; }
      .chart-box { height: 300px; }
    }
  </style>
</head>
<body>
  <div class="shell">
    <aside class="sidebar">
      <div class="brand">智能问数系统</div>
      <div class="subbrand">语义原生智能问数最小实现</div>
      <nav class="nav">
        <a class="active" href="/">问数首页</a>
        <a href="/dashboard">Dashboard</a>
        <a href="/cube-config">Cube 配置</a>
      </nav>
    </aside>
    <main class="main">
      <div class="wrap">
        <section class="hero">
          <h1>面向个人跨境卖家的亚马逊选品与竞品评论智能问数系统</h1>
          <div class="notice">
            时间提示：页面里的“最近 30 天 / 最近 90 天”当前不是相对今天计算，而是相对当前数据集的末尾日期 <strong>2023-09-09</strong> 回看。
            例如“最近 90 天”实际使用的时间范围是 <strong>2023-06-12 到 2023-09-09</strong>。
          </div>
        </section>

        <section class="panel">
          <div>__BADGES__</div>

          <div class="semantic-composer">
            <div class="composer-top">
              <div class="composer-top-head">
                <div class="composer-top-title">语义识别辅助</div>
                <div class="composer-top-note">这里展示当前业务域全部可问指标、维度；当前命中项会高亮，点击下方高亮词可切换候选。</div>
              </div>
              <div class="composer-lane">
                <div class="composer-lane-head">
                  <span class="composer-lane-label">指标</span>
                  <span class="composer-lane-hint">当前业务域全部指标</span>
                </div>
                <div id="metric-chip-row" class="composer-chip-row"></div>
              </div>
              <div class="composer-lane">
                <div class="composer-lane-head">
                  <span class="composer-lane-label">维度</span>
                  <span class="composer-lane-hint">当前业务域全部维度</span>
                </div>
                <div id="dimension-chip-row" class="composer-chip-row"></div>
              </div>
            </div>
            <textarea id="question" class="composer-textarea">__DEFAULT_QUESTION__</textarea>
            <div class="inline-preview-wrap">
              <div class="inline-preview-label">识别高亮预览</div>
              <div id="inline-preview" class="inline-preview"></div>
            </div>
            <div id="semantic-switcher" class="switcher-panel" hidden></div>
          </div>

          <div class="row">
            <label><input id="execute" type="checkbox" checked /> 执行真实查询</label>
            <button onclick="submitAsk()">提交到 /ask</button>
            <button class="secondary" onclick="submitPlan()">只看 /plan</button>
          </div>
        </section>

        <section class="panel">
          <div class="caption">
            <span>返回结果</span>
            <span id="latency" class="latency">返回时间：-</span>
          </div>
          <div id="result-view" class="result-stack">
            <div class="placeholder">等待请求。提交问题后，这里会展示摘要、图表、表格，以及实际使用的 Cube Query。</div>
          </div>
        </section>
      </div>
    </main>
  </div>

  <script>
    const resultView = document.getElementById("result-view");
    const questionInput = document.getElementById("question");
    const executeInput = document.getElementById("execute");
    const latencyEl = document.getElementById("latency");
    const metricChipRow = document.getElementById("metric-chip-row");
    const dimensionChipRow = document.getElementById("dimension-chip-row");
    const inlinePreview = document.getElementById("inline-preview");
    const semanticSwitcher = document.getElementById("semantic-switcher");
    const semanticCatalog = __SEMANTIC_CATALOG__;
    const chartTypeLabels = { bar: "柱状图", line: "折线图", pie: "饼图" };
    let activeChart = null;
    let activeChartType = "bar";
    let lastChartRows = [];
    let semanticMatches = [];
    let activeSwitcher = null;

    function setQuestion(value) {
      questionInput.value = value;
      syncSemanticComposer();
      questionInput.focus();
    }

    function escapeHtml(value) {
      return String(value ?? "")
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;");
    }

    function formatNumber(value) {
      if (!Number.isFinite(value)) return "-";
      if (Math.abs(value % 1) < 1e-9) {
        return value.toLocaleString("zh-CN", { maximumFractionDigits: 0 });
      }
      return value.toLocaleString("zh-CN", { minimumFractionDigits: 0, maximumFractionDigits: 4 });
    }

    function formatValue(value) {
      const numeric = Number(value);
      if (value !== null && value !== "" && Number.isFinite(numeric)) {
        return formatNumber(numeric);
      }
      if (Array.isArray(value)) return value.join(", ");
      if (value === null || value === undefined || value === "") return "-";
      if (typeof value === "object") return JSON.stringify(value);
      return String(value);
    }

    function shouldTruncateTableCell(key) {
      const normalized = String(key || "").toLowerCase();
      return normalized === "products.title" || normalized === "product_title";
    }

    function isNumericValue(value) {
      if (value === null || value === undefined || value === "") return false;
      return Number.isFinite(Number(value));
    }

    function uniqueLabels(values) {
      return [...new Set((values || []).map((item) => String(item || "").trim()).filter(Boolean))];
    }

    function findBestAlias(questionText, aliases) {
      let best = null;
      uniqueLabels(aliases).forEach((alias) => {
        const index = questionText.indexOf(alias);
        if (index < 0) return;
        if (!best || index < best.start || (index === best.start && alias.length > best.text.length)) {
          best = { start: index, end: index + alias.length, text: alias };
        }
      });
      return best;
    }

    function detectSemanticMatches(questionText) {
      const text = String(questionText || "");
      const candidates = [];
      ["metrics", "dimensions"].forEach((bucketName) => {
        const kind = bucketName === "metrics" ? "metric" : "dimension";
        (semanticCatalog[bucketName] || []).forEach((item) => {
          const matched = findBestAlias(text, [item.label, ...(item.aliases || [])]);
          if (!matched) return;
          candidates.push({
            kind,
            id: item.id,
            label: item.label,
            slot: item.slot || kind,
            member: item.member || "",
            hint: item.hint || "",
            priority: Number(item.priority || 0),
            start: matched.start,
            end: matched.end,
            matchedText: matched.text,
          });
        });
      });
      candidates.sort(
        (left, right) =>
          left.start - right.start
          || (right.end - right.start) - (left.end - left.start)
          || (Number(right.priority || 0) - Number(left.priority || 0))
      );
      const accepted = [];
      candidates.forEach((candidate) => {
        const overlap = accepted.some(
          (item) => !(candidate.end <= item.start || candidate.start >= item.end)
        );
        if (!overlap) accepted.push(candidate);
      });
      return accepted
        .sort((left, right) => left.start - right.start)
        .map((item, index) => ({ ...item, index }));
    }

    function buildInlinePreviewHtml(questionText, matches) {
      if (!String(questionText || "").trim()) {
        return '<span class="preview-placeholder">这里会按当前问题高亮展示已识别的指标和维度。</span>';
      }
      if (!matches.length) {
        return `<span class="plain">${escapeHtml(questionText)}</span>`;
      }
      const parts = [];
      let cursor = 0;
      matches.forEach((item) => {
        if (item.start > cursor) {
          parts.push(`<span class="plain">${escapeHtml(questionText.slice(cursor, item.start))}</span>`);
        }
        parts.push(
          `<button type="button" class="highlight ${item.kind}" onclick="openSemanticSwitcher(${item.index})" title="${escapeHtml((item.member || item.hint || item.label) + '，点击切换候选')}">${escapeHtml(questionText.slice(item.start, item.end))}</button>`
        );
        cursor = item.end;
      });
      if (cursor < questionText.length) {
        parts.push(`<span class="plain">${escapeHtml(questionText.slice(cursor))}</span>`);
      }
      return parts.join("");
    }

    function buildChipButton(item, kind, active) {
      return `
        <div class="semantic-chip-btn ${kind} ${active ? "active" : ""}" title="${escapeHtml(item.member || item.hint || item.label)}">
          <span class="semantic-chip-value">${escapeHtml(item.label)}</span>
        </div>
      `;
    }

    function renderChipLane(kind, host) {
      const sourceItems = kind === "metric" ? (semanticCatalog.metrics || []) : (semanticCatalog.dimensions || []);
      if (!sourceItems.length) {
        host.innerHTML =
          kind === "metric"
            ? '<span class="empty-chip">当前业务域还没有可展示指标。</span>'
            : '<span class="empty-chip">当前业务域还没有可展示维度。</span>';
        return;
      }
      const matchedIds = new Set(
        semanticMatches.filter((item) => item.kind === kind).map((item) => String(item.id))
      );
      host.innerHTML = sourceItems
        .map((item) => buildChipButton(item, kind, matchedIds.has(String(item.id))))
        .join("");
    }

    function closeSemanticSwitcher() {
      activeSwitcher = null;
      semanticSwitcher.hidden = true;
      semanticSwitcher.innerHTML = "";
    }

function openSemanticSwitcher(matchIndex) {
      const match = semanticMatches.find((item) => item.index === matchIndex);
      if (!match) {
        closeSemanticSwitcher();
        return;
      }
      activeSwitcher = matchIndex;
      const source = match.kind === "metric" ? semanticCatalog.metrics : semanticCatalog.dimensions;
      const options = [...(source || [])].sort((left, right) => {
        const leftCurrent = left.id === match.id ? 1 : 0;
        const rightCurrent = right.id === match.id ? 1 : 0;
        if (leftCurrent !== rightCurrent) return rightCurrent - leftCurrent;
        const leftSlot = (left.slot || match.kind) === match.slot ? 1 : 0;
        const rightSlot = (right.slot || match.kind) === match.slot ? 1 : 0;
        if (leftSlot !== rightSlot) return rightSlot - leftSlot;
        return Number(right.priority || 0) - Number(left.priority || 0);
      });
      const switcherTitle = match.kind === "metric" ? "切换指标" : "切换维度";
      semanticSwitcher.hidden = false;
      semanticSwitcher.innerHTML = `
        <div class="switcher-head">
          <div>
            <div class="switcher-title">${switcherTitle}</div>
            <div class="switcher-note">当前识别为“${escapeHtml(match.label)}”。选择其他候选后，会直接回写到问题文本里。</div>
          </div>
          <button type="button" class="switcher-close" onclick="closeSemanticSwitcher()">收起</button>
        </div>
        <div class="switcher-options">
          ${options
            .map(
              (item) => `
                <button
                  type="button"
                  class="switcher-option ${item.id === match.id ? "active" : ""}"
                  onclick='switchSemanticSelection(${match.index}, ${JSON.stringify(item.id)})'
                >
                  <span class="switcher-option-label">${escapeHtml(item.label)}</span>
                  <span class="switcher-option-meta">${escapeHtml(item.member || "")}</span>
                  <span class="switcher-option-meta">${escapeHtml(item.hint || "")}</span>
                </button>
              `
            )
            .join("")}
        </div>
      `;
    }

    function switchSemanticSelection(matchIndex, nextId) {
      const match = semanticMatches.find((item) => item.index === matchIndex);
      if (!match) return;
      const source = match.kind === "metric" ? semanticCatalog.metrics : semanticCatalog.dimensions;
      const next = (source || []).find((item) => item.id === nextId);
      if (!next) return;
      const currentText = questionInput.value || "";
      questionInput.value = `${currentText.slice(0, match.start)}${next.label}${currentText.slice(match.end)}`;
      syncSemanticComposer();
      const nextMatch = semanticMatches.find((item) => item.id === next.id && item.kind === match.kind);
      if (nextMatch) {
        openSemanticSwitcher(nextMatch.index);
      } else {
        closeSemanticSwitcher();
      }
      questionInput.focus();
    }

    function syncSemanticComposer() {
      semanticMatches = detectSemanticMatches(questionInput.value || "");
      renderChipLane("metric", metricChipRow);
      renderChipLane("dimension", dimensionChipRow);
      inlinePreview.innerHTML = buildInlinePreviewHtml(questionInput.value || "", semanticMatches);
      if (activeSwitcher !== null) {
        const stillExists = semanticMatches.some((item) => item.index === activeSwitcher);
        if (stillExists) {
          openSemanticSwitcher(activeSwitcher);
        } else {
          closeSemanticSwitcher();
        }
      }
    }

    function getDateRange(query) {
      const item = query?.timeDimensions?.[0];
      const range = item?.dateRange;
      if (Array.isArray(range) && range.length === 2) {
        return `${range[0]} 到 ${range[1]}`;
      }
      return null;
    }

    function buildSummaryCard(title, summary, metaItems = []) {
      const chips = metaItems.length
        ? `<div class="meta-row">${metaItems.map((item) => `<span class="chip"><strong>${escapeHtml(item.label)}</strong>${escapeHtml(item.value)}</span>`).join("")}</div>`
        : "";
      return `
        <section class="card summary-card">
          <div class="summary-title">${escapeHtml(title)}</div>
          <div class="summary-text">${escapeHtml(summary)}</div>
          ${chips}
        </section>
      `;
    }

    function buildListCard(title, items) {
      if (!items || !items.length) return "";
      return `
        <section class="card">
          <div class="section-title">${escapeHtml(title)}</div>
          <ul class="list">${items.map((item) => `<li>${escapeHtml(item)}</li>`).join("")}</ul>
        </section>
      `;
    }

    function buildAuditCard(audit) {
      if (!audit) return "";
      const members = audit.members || {};
      const lines = [
        `Intent: ${audit.intent || "-"}`,
        `Time Dimension: ${audit.timeDimension || "-"}`,
        `Date Range: ${Array.isArray(audit.dateRange) ? audit.dateRange.join(" 到 ") : "-"}`,
        `Measures: ${(members.measures || []).join(", ") || "-"}`,
        `Dimensions: ${(members.dimensions || []).join(", ") || "-"}`,
        `Segments: ${(members.segments || []).join(", ") || "-"}`,
        `Filters: ${(members.filters || []).map((item) => item.member + " " + item.operator + " " + (item.values || []).join("/")).join("; ") || "-"}`,
      ];
      return buildListCard("Audit", lines);
    }

    function buildCodeCard(title, payload) {
      return `
        <section class="card">
          <div class="section-title">${escapeHtml(title)}</div>
          <pre class="code-block">${escapeHtml(JSON.stringify(payload, null, 2))}</pre>
        </section>
      `;
    }

    function buildEvidenceCards(evidence, supportingReviews, painPointSummary) {
      const blocks = [];
      const effectiveEvidence = evidence || {};
      const effectiveSupportingReviews = supportingReviews || effectiveEvidence.supportingReviews || [];
      const effectivePainPointSummary = painPointSummary || effectiveEvidence.painPointSummary || [];
      if (effectiveEvidence.strategy || effectiveEvidence.attached) {
        blocks.push(
          buildSummaryCard("证据链", effectiveEvidence.attached ? "当前结果已附带代表性评论证据与痛点聚合。" : "当前结果未附带评论证据。", [
            { label: "Strategy", value: effectiveEvidence.strategy || "-" },
            { label: "Reviews", value: String(effectiveSupportingReviews.length) },
            { label: "Pain Points", value: String(effectivePainPointSummary.length) },
          ])
        );
      }
      if (effectivePainPointSummary.length) {
        blocks.push(buildTableCard("Pain Point Summary", effectivePainPointSummary));
      }
      if (effectiveSupportingReviews.length) {
        blocks.push(buildTableCard("Supporting Reviews", effectiveSupportingReviews));
      }
      return blocks;
    }

    function buildScoreBreakdownCard(scoreBreakdown) {
      const breakdown = scoreBreakdown || {};
      if (!breakdown.attached) return "";
      const topEntity = breakdown.topEntity || {};
      const reason = breakdown.topReason || "未提供分数理由。";
      const lines = (breakdown.components || [])
        .filter((item) => item && item.label)
        .map((item) => `${item.label}: ${formatValue(item.value)}`);
      return `
        <section class="card">
          <div class="section-title">分数解释</div>
          <div class="summary-text">当前最高机会商品是 ${escapeHtml(topEntity.title || topEntity.productId || "-")}。${escapeHtml(reason)}</div>
          ${lines.length ? `<ul class="list">${lines.map((item) => `<li>${escapeHtml(item)}</li>`).join("")}</ul>` : ""}
        </section>
      `;
    }

    function buildRawDetails(payload) {
      return `
        <details class="card raw-details">
          <summary>原始返回</summary>
          <pre class="raw-output">${escapeHtml(JSON.stringify(payload, null, 2))}</pre>
        </details>
      `;
    }

    function buildTableCard(title, rows) {
      if (!rows || !rows.length) return "";
      const columns = Object.keys(rows[0]);
      const header = columns.map((key) => `<th>${escapeHtml(key)}</th>`).join("");
      const body = rows.map((row) => {
        const cells = columns.map((key) => {
          const truncate = shouldTruncateTableCell(key);
          const klass = [isNumericValue(row[key]) ? "num" : "", truncate ? "truncate-col" : ""].filter(Boolean).join(" ");
          const text = formatValue(row[key]);
          const content = truncate
            ? `<span class="truncate-text">${escapeHtml(text)}</span>`
            : escapeHtml(text);
          const titleAttr = truncate ? ` title="${escapeHtml(String(text))}"` : "";
          return `<td class="${klass}"${titleAttr}>${content}</td>`;
        }).join("");
        return `<tr>${cells}</tr>`;
      }).join("");
      return `
        <section class="card">
          <div class="section-title">${escapeHtml(title)}</div>
          <div class="table-wrap">
            <table>
              <thead><tr>${header}</tr></thead>
              <tbody>${body}</tbody>
            </table>
          </div>
        </section>
      `;
    }

    function deriveChartSpec(rows) {
      if (!rows || !rows.length) return null;
      const columns = Object.keys(rows[0]);
      const labelKey = columns.find((key) => !isNumericValue(rows[0][key])) || columns[0];
      const numericKeys = columns.filter((key) => rows.some((row) => isNumericValue(row[key])));
      if (!labelKey || !numericKeys.length) return null;
      return { labelKey, numericKeys };
    }

    function renderChartCard(rows) {
      const spec = deriveChartSpec(rows);
      if (!spec) return "";
      lastChartRows = rows;
      return `
        <section class="card">
          <div class="chart-head">
            <div>
              <div class="section-title">统计图</div>
              <div class="muted">右上角可以在柱状图、折线图和饼图之间切换。</div>
            </div>
            <div class="chart-actions">
              ${["bar", "line", "pie"].map((type) => `<button class="chart-toggle ${type === activeChartType ? "active" : ""}" type="button" onclick="updateChartType('${type}')">${chartTypeLabels[type]}</button>`).join("")}
            </div>
          </div>
          <div id="chart-box" class="chart-box"></div>
        </section>
      `;
    }

    function buildChartOption(rows, type) {
      const spec = deriveChartSpec(rows);
      if (!spec) return null;
      const labels = rows.map((row) => String(row[spec.labelKey] ?? "-"));
      const series = spec.numericKeys.map((key) => ({
        name: key,
        type: type === "pie" ? "pie" : type,
        radius: type === "pie" ? "62%" : undefined,
        smooth: type === "line",
        data: type === "pie"
          ? rows.map((row) => ({ name: String(row[spec.labelKey] ?? "-"), value: Number(row[key] ?? 0) }))
          : rows.map((row) => Number(row[key] ?? 0)),
      }));

      if (type === "pie") {
        return {
          tooltip: { trigger: "item" },
          legend: { bottom: 0 },
          series: [series[0]],
        };
      }

      return {
        tooltip: { trigger: "axis" },
        legend: { top: 0 },
        grid: { left: 48, right: 24, top: 40, bottom: 36 },
        xAxis: {
          type: "category",
          data: labels,
          axisLabel: { interval: 0, rotate: labels.length > 6 ? 25 : 0 },
        },
        yAxis: { type: "value" },
        series,
      };
    }

    function paintChart() {
      const target = document.getElementById("chart-box");
      if (!target || !lastChartRows.length) return;
      if (activeChart) {
        activeChart.dispose();
      }
      activeChart = echarts.init(target);
      const option = buildChartOption(lastChartRows, activeChartType);
      if (option) {
        activeChart.setOption(option);
      }
      document.querySelectorAll(".chart-toggle").forEach((button) => {
        button.classList.toggle("active", button.textContent === chartTypeLabels[activeChartType]);
      });
    }

    function updateChartType(type) {
      activeChartType = type;
      paintChart();
    }

    function renderPlanResponse(payload, raw) {
      const dateRange = getDateRange(payload.query);
      const segments = payload.query?.segments || [];
      resultView.innerHTML = [
        buildSummaryCard(payload.title, "已生成受控 Cube Query，当前未执行真实查询。", [
          { label: "Intent", value: payload.intent || "-" },
          { label: "Date Range", value: dateRange || "-" },
          { label: "Segments", value: segments.length ? segments.join(", ") : "-" },
        ]),
        buildAuditCard(payload.audit),
        buildListCard("Assumptions", payload.assumptions || []),
        buildListCard("Post Processing", payload.post_processing || []),
        buildCodeCard("Cube Query", payload.query || {}),
        buildRawDetails(raw),
      ].filter(Boolean).join("");
    }

    function renderAskResponse(payload, raw) {
      const dateRange = getDateRange(payload.query);
      const segments = payload.query?.segments || [];
      const rows = payload.rows || [];
      const blocks = [
        buildSummaryCard(payload.title, payload.summary || "查询已执行。", [
          { label: "Rows", value: String(payload.rowCount ?? rows.length ?? 0) },
          { label: "Date Range", value: dateRange || "-" },
          { label: "Segments", value: segments.length ? segments.join(", ") : "-" },
        ]),
        buildListCard("Assumptions", payload.assumptions || []),
      ];
      blocks.push(buildAuditCard(payload.audit));
      blocks.push(buildScoreBreakdownCard(payload.scoreBreakdown));
      const chartCard = renderChartCard(rows);
      if (chartCard) blocks.push(chartCard);
      blocks.push(buildTableCard("结果表格", rows));
      blocks.push(...buildEvidenceCards(payload.evidence, payload.supportingReviews, payload.painPointSummary));
      blocks.push(buildListCard("Post Processing", payload.postProcessing || []));
      blocks.push(buildCodeCard("Cube Query", payload.query || {}));
      blocks.push(buildRawDetails(raw));
      resultView.innerHTML = blocks.filter(Boolean).join("");
      paintChart();
    }

    function renderError(result) {
      const detail = typeof result.body === "object" && result.body ? (result.body.detail || JSON.stringify(result.body)) : String(result.body);
      resultView.innerHTML = `
        <section class="card error-card">
          <div class="summary-title">请求失败</div>
          <div class="summary-text">状态码 ${escapeHtml(result.status)}。${escapeHtml(detail)}</div>
        </section>
        ${buildRawDetails(result.body)}
      `;
    }

    function renderResponse(result) {
      if (result.status >= 400) {
        renderError(result);
        return;
      }
      if (result.body?.mode === "plan") {
        renderPlanResponse(result.body.plan || result.body, result.body);
        return;
      }
      if (result.body?.mode === "execute") {
        renderAskResponse(result.body, result.body);
        return;
      }
      if (result.body?.query) {
        renderPlanResponse(result.body, result.body);
        return;
      }
      resultView.innerHTML = buildRawDetails(result.body);
    }

    async function postJson(url, payload) {
      const startedAt = performance.now();
      const res = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });
      const text = await res.text();
      const elapsedMs = performance.now() - startedAt;
      let parsed = text;
      try { parsed = JSON.parse(text); } catch (_) {}
      return { status: res.status, body: parsed, elapsedMs };
    }

    async function submitAsk() {
      resultView.innerHTML = '<div class="placeholder">请求中...</div>';
      latencyEl.textContent = "返回时间：计算中...";
      const payload = { question: questionInput.value, execute: executeInput.checked };
      const result = await postJson("/ask", payload);
      latencyEl.textContent = `返回时间：${(result.elapsedMs / 1000).toFixed(2)}s`;
      renderResponse(result);
    }

    async function submitPlan() {
      resultView.innerHTML = '<div class="placeholder">请求中...</div>';
      latencyEl.textContent = "返回时间：计算中...";
      const payload = { question: questionInput.value, execute: false };
      const result = await postJson("/plan", payload);
      latencyEl.textContent = `返回时间：${(result.elapsedMs / 1000).toFixed(2)}s`;
      renderResponse(result);
    }

    questionInput.addEventListener("input", () => {
      closeSemanticSwitcher();
      syncSemanticComposer();
    });
    syncSemanticComposer();
  </script>
</body>
</html>
"""
    return (
        template.replace("__BADGES__", badges_html)
        .replace("__DEFAULT_QUESTION__", html.escape(sample_question))
        .replace("__SEMANTIC_CATALOG__", semantic_catalog_json)
    )


def _render_cube_config_page() -> str:
    models = _load_cube_models()
    cards_html = []
    for model in models:
        cards_html.append(
            f"""
            <section class="cube-card">
              <div class="cube-card-head">
                <div>
                  <div class="cube-title">{html.escape(str(model["name"]))}</div>
                  <div class="cube-subtitle">{html.escape(str(model["sql_table"]))}</div>
                </div>
                <button class="preview-btn" type="button" onclick='openPreview({json.dumps(str(model["name"]))})'>右侧预览</button>
              </div>
              <div class="meta">
                <span class="tag">{html.escape(str(model["file_name"]))}</span>
                <span class="tag">{len(model["measures"])} measures</span>
                <span class="tag">{len(model["dimensions"])} dimensions</span>
                <span class="tag">{len(model["segments"])} segments</span>
                <span class="tag">{len(model["pre_aggregations"])} pre-aggregations</span>
                <span class="tag">{len(model["joins"])} joins</span>
              </div>
              <p class="card-note">点击右侧预览后，会在页面右侧展开当前 cube 的语义层定义、物理表结构，以及通过 Cube 执行得到的 sample data。</p>
            </section>
            """
        )

    template = """
<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Cube 配置</title>
  <style>
    :root {
      color-scheme: light;
      --bg: #f6f7fb;
      --panel: #ffffff;
      --ink: #111827;
      --muted: #6b7280;
      --line: #dbe1ea;
      --accent: #0f766e;
      --accent-2: #0b5d56;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
      background: linear-gradient(180deg, #eef4f8 0%, var(--bg) 100%);
      color: var(--ink);
    }
    .shell {
      display: grid;
      grid-template-columns: 240px minmax(0, 1fr);
      min-height: 100vh;
    }
    .sidebar {
      background: #f1f6fa;
      border-right: 1px solid var(--line);
      padding: 24px 18px;
      position: sticky;
      top: 0;
      height: 100vh;
    }
    .brand {
      font-size: 24px;
      font-weight: 700;
      margin-bottom: 8px;
    }
    .subbrand {
      color: var(--muted);
      font-size: 13px;
      line-height: 1.6;
      margin-bottom: 24px;
    }
    .nav {
      display: flex;
      flex-direction: column;
      gap: 10px;
    }
    .nav a {
      display: block;
      padding: 12px 14px;
      border-radius: 12px;
      color: #24404a;
      text-decoration: none;
      border: 1px solid transparent;
      background: transparent;
    }
    .nav a:hover {
      background: #e8f3f1;
      border-color: #d4e8e4;
    }
    .nav a.active {
      background: #dff1ee;
      border-color: #c5e5df;
      color: var(--accent-2);
      font-weight: 600;
    }
    .main { min-width: 0; }
    .wrap {
      max-width: 1240px;
      margin: 32px auto;
      padding: 0 20px 40px;
    }
    .hero, .cube-card, .drawer-panel {
      background: white;
      border: 1px solid #dbe1ea;
      border-radius: 18px;
      box-shadow: 0 10px 30px rgba(15, 23, 42, 0.05);
    }
    .hero {
      padding: 24px 26px;
      margin-bottom: 18px;
    }
    .cube-card {
      padding: 22px;
      margin-bottom: 16px;
    }
    .cube-card-head {
      display: flex;
      align-items: flex-start;
      justify-content: space-between;
      gap: 16px;
      margin-bottom: 14px;
    }
    .cube-title {
      font-size: 22px;
      font-weight: 700;
      margin-bottom: 6px;
    }
    .cube-subtitle {
      color: #64748b;
      font-size: 13px;
    }
    .preview-btn {
      border: 0;
      border-radius: 12px;
      background: var(--accent);
      color: white;
      padding: 10px 14px;
      font: inherit;
      cursor: pointer;
    }
    .preview-btn:hover { background: var(--accent-2); }
    h1 {
      margin: 0 0 10px;
      font-size: 32px;
    }
    h2, h3 { margin: 0 0 12px; }
    p {
      margin: 0;
      color: var(--muted);
      line-height: 1.6;
    }
    .meta {
      display: flex;
      gap: 10px;
      flex-wrap: wrap;
      margin-bottom: 14px;
    }
    .tag {
      display: inline-block;
      padding: 7px 10px;
      border-radius: 999px;
      background: #eef7f5;
      border: 1px solid #d6ebe8;
      color: #0b5d56;
      font-size: 13px;
    }
    .card-note {
      color: #475569;
      line-height: 1.7;
    }
    .overlay {
      position: fixed;
      inset: 0;
      background: rgba(15, 23, 42, 0.38);
      opacity: 0;
      pointer-events: none;
      transition: opacity 0.18s ease;
    }
    .overlay.open {
      opacity: 1;
      pointer-events: auto;
    }
    .drawer {
      position: fixed;
      top: 0;
      right: -980px;
      width: min(980px, 92vw);
      height: 100vh;
      padding: 20px;
      transition: right 0.22s ease;
      z-index: 30;
    }
    .drawer.open { right: 0; }
    .drawer-panel {
      height: 100%;
      display: flex;
      flex-direction: column;
      overflow: hidden;
    }
    .drawer-head {
      display: flex;
      align-items: flex-start;
      justify-content: space-between;
      gap: 16px;
      padding: 24px 28px 18px;
      border-bottom: 1px solid #e6ebf2;
    }
    .drawer-title {
      font-size: 24px;
      font-weight: 700;
      margin-bottom: 8px;
    }
    .drawer-subtitle {
      color: #64748b;
      font-size: 14px;
    }
    .drawer-close {
      width: 44px;
      height: 44px;
      border-radius: 999px;
      border: 0;
      background: #f1f5f9;
      color: #1f2937;
      font-size: 24px;
      line-height: 1;
      cursor: pointer;
    }
    .drawer-body {
      flex: 1;
      overflow: auto;
      padding: 24px 28px 28px;
      background: #fcfdff;
    }
    .preview-section {
      border: 1px solid #e6ebf2;
      border-radius: 16px;
      background: white;
      padding: 18px;
      margin-bottom: 16px;
    }
    .metric-row {
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      margin-top: 12px;
      margin-bottom: 14px;
    }
    .metric-chip {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 7px 10px;
      border-radius: 999px;
      background: #eef7f5;
      border: 1px solid #d6ebe8;
      color: #0b5d56;
      font-size: 13px;
    }
    .semantic-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 16px;
      margin-top: 14px;
    }
    .semantic-box h4 {
      margin: 0 0 8px;
      font-size: 14px;
    }
    .semantic-box ul {
      margin: 0;
      padding-left: 20px;
      line-height: 1.7;
      color: #334155;
    }
    .preview-note {
      color: #475569;
      line-height: 1.7;
      font-size: 14px;
    }
    .raw-block {
      margin-top: 14px;
      border-top: 1px solid #e6ebf2;
      padding-top: 12px;
    }
    .raw-block summary {
      cursor: pointer;
      list-style: none;
      font-weight: 600;
      color: #24404a;
      user-select: none;
      margin-bottom: 12px;
    }
    .raw-block summary::-webkit-details-marker { display: none; }
    .raw-block summary::before {
      content: "▸";
      display: inline-block;
      margin-right: 8px;
      color: var(--accent-2);
      transition: transform 0.15s ease;
    }
    .raw-block[open] summary::before { transform: rotate(90deg); }
    .raw-block pre {
      margin: 0;
      white-space: pre-wrap;
      word-break: break-word;
      background: #0f172a;
      color: #e5eefc;
      border-radius: 14px;
      padding: 16px;
      overflow: auto;
      font-size: 13px;
      line-height: 1.6;
    }
    .tab-bar {
      display: inline-flex;
      gap: 8px;
      padding: 4px;
      border: 1px solid #dbe1ea;
      border-radius: 999px;
      background: #f8fafc;
      margin-bottom: 14px;
    }
    .tab-btn {
      border: 0;
      background: transparent;
      color: #24404a;
      border-radius: 999px;
      padding: 9px 14px;
      font: inherit;
      cursor: pointer;
    }
    .tab-btn.active {
      background: #0f766e;
      color: white;
      font-weight: 600;
    }
    .tab-panel { display: none; }
    .tab-panel.active { display: block; }
    .table-wrap {
      overflow: auto;
      border: 1px solid #e5e7eb;
      border-radius: 14px;
      background: white;
    }
    .preview-table {
      width: 100%;
      border-collapse: collapse;
      min-width: 980px;
      table-layout: auto;
    }
    .preview-table th,
    .preview-table td {
      padding: 11px 12px;
      border-bottom: 1px solid #e5e7eb;
      text-align: left;
      vertical-align: top;
      font-size: 14px;
      overflow-wrap: anywhere;
    }
    .preview-table th {
      white-space: normal;
      line-height: 1.4;
      font-weight: 700;
    }
    .preview-table thead {
      background: #f8fafc;
      position: sticky;
      top: 0;
      z-index: 1;
    }
    .preview-table tbody tr:hover { background: #fafdfd; }
    .preview-table td.col-id,
    .preview-table td.col-date,
    .preview-table td.col-flag,
    .preview-table td.col-metric {
      white-space: nowrap;
    }
    .preview-table .col-id { width: 150px; }
    .preview-table .col-date { width: 210px; }
    .preview-table .col-flag { width: 120px; }
    .preview-table .col-metric { width: 220px; }
    .preview-table .col-title { width: 340px; }
    .preview-table .col-text { width: 420px; }
    .preview-table .col-default { width: 220px; }
    .loading, .error, .empty {
      padding: 18px;
      border-radius: 14px;
      line-height: 1.7;
    }
    .loading {
      background: #f8fafc;
      border: 1px solid #e5e7eb;
      color: #475569;
    }
    .error {
      background: #fff1f2;
      border: 1px solid #fecdd3;
      color: #9f1239;
    }
    .empty {
      background: #f8fafc;
      border: 1px dashed #dbe1ea;
      color: #64748b;
    }
    @media (max-width: 900px) {
      .shell { grid-template-columns: 1fr; }
      .sidebar {
        position: static;
        height: auto;
        border-right: 0;
        border-bottom: 1px solid #dbe1ea;
      }
      .drawer {
        width: 100vw;
        right: -100vw;
        padding: 0;
      }
      .drawer-panel {
        border-radius: 0;
        height: 100vh;
      }
      .semantic-grid {
        grid-template-columns: 1fr;
      }
      h1 { font-size: 24px; }
    }
  </style>
</head>
<body>
  <div class="shell">
    <aside class="sidebar">
      <div class="brand">智能问数系统</div>
      <div class="subbrand">语义原生智能问数最小实现</div>
      <nav class="nav">
        <a href="/">问数首页</a>
        <a href="/dashboard">Dashboard</a>
        <a class="active" href="/cube-config">Cube 配置</a>
      </nav>
    </aside>
    <main class="main">
      <div class="wrap">
        <section class="hero">
          <h1>Cube 配置总览</h1>
          <p>这里按 cube 展示当前统一语义层。右侧预览会同时展开 semantic model、segments、pre-aggregations、底层物理 schema，以及通过 Cube 执行的 sample query 结果。</p>
        </section>
        __CARDS__
      </div>
    </main>
  </div>

  <div id="overlay" class="overlay" onclick="closePreview()"></div>
  <aside id="drawer" class="drawer" aria-hidden="true">
    <section class="drawer-panel">
      <div class="drawer-head">
        <div>
          <div id="drawer-title" class="drawer-title">Cube 预览</div>
          <div id="drawer-subtitle" class="drawer-subtitle">点击左侧卡片开始查看</div>
        </div>
        <button class="drawer-close" type="button" onclick="closePreview()">×</button>
      </div>
      <div id="drawer-body" class="drawer-body">
        <div class="empty">还没有选择 cube。点击任意卡片上的“右侧预览”即可展开详情。</div>
      </div>
    </section>
  </aside>

  <script>
    const overlayEl = document.getElementById("overlay");
    const drawerEl = document.getElementById("drawer");
    const drawerTitleEl = document.getElementById("drawer-title");
    const drawerSubtitleEl = document.getElementById("drawer-subtitle");
    const drawerBodyEl = document.getElementById("drawer-body");

    function escapeHtml(value) {
      return String(value ?? "")
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;");
    }

    function formatValue(value, columnName = "") {
      if (value === null || value === undefined || value === "") return "-";
      if (Array.isArray(value)) return value.join(", ");
      if (typeof value === "object") return JSON.stringify(value);
      const key = String(columnName || "").toLowerCase();
      if (key.includes("id")) {
        return String(value);
      }
      const numeric = Number(value);
      if (Number.isFinite(numeric)) {
        return numeric.toLocaleString("zh-CN", {
          minimumFractionDigits: 2,
          maximumFractionDigits: 2
        });
      }
      return String(value);
    }

    function openDrawerShell() {
      overlayEl.classList.add("open");
      drawerEl.classList.add("open");
      drawerEl.setAttribute("aria-hidden", "false");
    }

    function closePreview() {
      overlayEl.classList.remove("open");
      drawerEl.classList.remove("open");
      drawerEl.setAttribute("aria-hidden", "true");
    }

    function switchPreviewTab(tabName) {
      document.querySelectorAll("[data-preview-tab]").forEach((button) => {
        button.classList.toggle("active", button.dataset.previewTab === tabName);
      });
      document.querySelectorAll("[data-preview-panel]").forEach((panel) => {
        panel.classList.toggle("active", panel.dataset.previewPanel === tabName);
      });
    }

    function renderList(items, emptyText) {
      if (!items || !items.length) {
        return `<div class="empty">${escapeHtml(emptyText)}</div>`;
      }
      return `<ul>${items.map((item) => `<li>${escapeHtml(item)}</li>`).join("")}</ul>`;
    }

    function renderSchemaTable(columns) {
      if (!columns || !columns.length) {
        return '<div class="empty">没有读取到物理表字段。</div>';
      }
      const rows = columns.map((column) => `
        <tr>
          <td class="col-title">${escapeHtml(column.column_name)}</td>
          <td class="col-default">${escapeHtml(column.data_type)}</td>
          <td class="col-flag">${escapeHtml(column.is_nullable)}</td>
        </tr>
      `).join("");
      return `
        <div class="table-wrap">
          <table class="preview-table">
            <thead>
              <tr>
                <th class="col-title">column</th>
                <th class="col-default">type</th>
                <th class="col-flag">nullable</th>
              </tr>
            </thead>
            <tbody>${rows}</tbody>
          </table>
        </div>
      `;
    }

    function renderPreviewDataTable(rows) {
      if (!rows || !rows.length) {
        return '<div class="empty">当前 sample query 没有返回数据。</div>';
      }
      const columnClass = (column) => {
        const key = String(column || "").toLowerCase();
        if (key.includes("reviewid") || key.includes("productid") || key.endsWith(".id")) return "col-id";
        if (key.includes("date") || key.includes("timestamp")) return "col-date";
        if (key.includes("verified") || key.includes("nullable")) return "col-flag";
        if (key.includes("title")) return "col-title";
        if (key.includes("text") || key.includes("description")) return "col-text";
        if (key.includes("count") || key.includes("rate") || key.includes("avg") || key.includes("velocity") || key.includes("score")) return "col-metric";
        return "col-default";
      };
      const columns = Object.keys(rows[0]);
      const colgroup = columns.map((column) => `<col class="${columnClass(column)}" />`).join("");
      const head = columns.map((item) => `<th class="${columnClass(item)}">${escapeHtml(item)}</th>`).join("");
      const body = rows.map((row) =>
        `<tr>${columns.map((column) => `<td class="${columnClass(column)}">${escapeHtml(formatValue(row[column], column))}</td>`).join("")}</tr>`
      ).join("");
      return `<div class="table-wrap"><table class="preview-table"><colgroup>${colgroup}</colgroup><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table></div>`;
    }

    function summarizePreAggregation(item) {
      const dimensions = (item.dimensions || []).length;
      const measures = (item.measures || []).length;
      const timeDimension = item.time_dimension ? `, time=${item.time_dimension}` : "";
      const granularity = item.granularity ? `, granularity=${item.granularity}` : "";
      return `${item.name || "-"} | measures=${measures}, dimensions=${dimensions}${timeDimension}${granularity}`;
    }

    async function openPreview(cubeName) {
      openDrawerShell();
      drawerTitleEl.textContent = cubeName;
      drawerSubtitleEl.textContent = "加载中...";
      drawerBodyEl.innerHTML = '<div class="loading">正在加载 semantic model、物理 schema 和 Cube sample data...</div>';

      try {
        const response = await fetch(`/api/cube-config/${encodeURIComponent(cubeName)}/preview`);
        const payload = await response.json();
        if (!response.ok) {
          throw new Error(payload && payload.detail ? payload.detail : `HTTP ${response.status}`);
        }

        drawerTitleEl.textContent = payload.cube.name;
        drawerSubtitleEl.textContent = `${payload.cube.sql_table} · ${payload.cube.file_name}`;

        const joinItems = (payload.cube.joins || []).map((item) => `${item.name || ""} · ${item.relationship || ""}`);
        const measureItems = (payload.cube.measures || []).map((item) => `${item.name || ""} · ${item.type || ""}`);
        const dimensionItems = (payload.cube.dimensions || []).map((item) => `${item.name || ""} · ${item.type || ""}`);
        const segmentItems = (payload.cube.segments || []).map((item) => `${item.name || ""} · ${item.sql || ""}`);
        const preAggregationItems = (payload.cube.pre_aggregations || []).map((item) => summarizePreAggregation(item));

        const schemaSection = payload.physical_schema_error
          ? `<div class="error">${escapeHtml(payload.physical_schema_error)}</div>`
          : renderSchemaTable(payload.physical_schema || []);
        const sampleSection = payload.sample_error
          ? `<div class="error">${escapeHtml(payload.sample_error)}</div>`
          : renderPreviewDataTable(payload.sample_rows || []);

        drawerBodyEl.innerHTML = `
          <section class="preview-section">
            <h3>Semantic Model</h3>
            <div class="metric-row">
              <span class="metric-chip">${escapeHtml(payload.cube.file_name)}</span>
              <span class="metric-chip">${escapeHtml(payload.cube.sql_table)}</span>
              <span class="metric-chip">${(payload.cube.measures || []).length} measures</span>
              <span class="metric-chip">${(payload.cube.dimensions || []).length} dimensions</span>
              <span class="metric-chip">${(payload.cube.segments || []).length} segments</span>
              <span class="metric-chip">${(payload.cube.pre_aggregations || []).length} pre-aggregations</span>
            </div>
            <div class="preview-note">这一层是当前 cube 的语义定义。这里展示的不只是基本指标和维度，也包括可复用的 segments、pre-aggregations，以及用于智能问数的派生信号指标。</div>
            <div class="semantic-grid">
              <div class="semantic-box">
                <h4>Joins</h4>
                ${renderList(joinItems, "无 joins")}
              </div>
              <div class="semantic-box">
                <h4>Measures</h4>
                ${renderList(measureItems, "无 measures")}
              </div>
              <div class="semantic-box">
                <h4>Dimensions</h4>
                ${renderList(dimensionItems, "无 dimensions")}
              </div>
              <div class="semantic-box">
                <h4>Segments</h4>
                ${renderList(segmentItems, "无 segments")}
              </div>
              <div class="semantic-box" style="grid-column: 1 / -1;">
                <h4>Pre-Aggregations</h4>
                ${renderList(preAggregationItems, "无 pre-aggregations")}
              </div>
            </div>
            <details class="raw-block">
              <summary>Raw YAML</summary>
              <pre>${escapeHtml(payload.cube.raw_text || "")}</pre>
            </details>
          </section>

          <section class="preview-section">
            <h3>预览详情</h3>
            <div class="tab-bar">
              <button class="tab-btn active" type="button" data-preview-tab="schema" onclick="switchPreviewTab('schema')">表模式预览</button>
              <button class="tab-btn" type="button" data-preview-tab="data" onclick="switchPreviewTab('data')">Data 预览</button>
            </div>

            <div class="tab-panel active" data-preview-panel="schema">
              <div class="preview-note">这里展示的是底层 <code>${escapeHtml(payload.cube.sql_table)}</code> 的真实物理列结构，来自 Postgres 元数据。</div>
              <div style="margin-top: 14px;">${schemaSection}</div>
            </div>

            <div class="tab-panel" data-preview-panel="data">
              <div class="preview-note">这里展示的是通过 Cube 执行的固定 sample query，不是直接 <code>SELECT * FROM</code> 底表。这能更直接体现 semantic layer、segments 和 pre-aggregation 对查询的承载方式。</div>
              <div style="margin-top: 14px;">${sampleSection}</div>
              <details class="raw-block" style="margin-top: 14px;">
                <summary>Sample Query</summary>
                <pre>${escapeHtml(JSON.stringify(payload.sample_query || {}, null, 2))}</pre>
              </details>
            </div>
          </section>
        `;

        switchPreviewTab("schema");
      } catch (error) {
        drawerSubtitleEl.textContent = "加载失败";
        drawerBodyEl.innerHTML = `<div class="error">加载 preview 失败：${escapeHtml(error.message || String(error))}</div>`;
      }
    }
  </script>
</body>
</html>
"""
    return template.replace("__CARDS__", "".join(cards_html))


def _render_dashboard_page() -> str:
    return """
<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Dashboard</title>
  <script src="https://cdn.jsdelivr.net/npm/echarts@5/dist/echarts.min.js"></script>
  <style>
    :root {
      color-scheme: light;
      --bg: #f6f7fb;
      --panel: #ffffff;
      --ink: #111827;
      --muted: #6b7280;
      --line: #dbe1ea;
      --accent: #0f766e;
      --accent-2: #0b5d56;
      --warm: #fff7e8;
      --warm-line: #f0d7a4;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
      background: linear-gradient(180deg, #eef4f8 0%, var(--bg) 100%);
      color: var(--ink);
    }
    .shell {
      display: grid;
      grid-template-columns: 240px minmax(0, 1fr);
      min-height: 100vh;
    }
    .sidebar {
      background: #f1f6fa;
      border-right: 1px solid var(--line);
      padding: 24px 18px;
      position: sticky;
      top: 0;
      height: 100vh;
    }
    .brand {
      font-size: 24px;
      font-weight: 700;
      margin-bottom: 8px;
    }
    .subbrand {
      color: var(--muted);
      font-size: 13px;
      line-height: 1.6;
      margin-bottom: 24px;
    }
    .nav {
      display: flex;
      flex-direction: column;
      gap: 10px;
    }
    .nav a {
      display: block;
      padding: 12px 14px;
      border-radius: 12px;
      color: #24404a;
      text-decoration: none;
      border: 1px solid transparent;
      background: transparent;
    }
    .nav a:hover {
      background: #e8f3f1;
      border-color: #d4e8e4;
    }
    .nav a.active {
      background: #dff1ee;
      border-color: #c5e5df;
      color: var(--accent-2);
      font-weight: 600;
    }
    .main { min-width: 0; }
    .wrap {
      max-width: 1420px;
      margin: 36px auto;
      padding: 0 20px 40px;
    }
    .hero, .card {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 18px;
      box-shadow: 0 10px 30px rgba(15, 23, 42, 0.05);
    }
    .hero {
      padding: 24px 26px;
      margin-bottom: 18px;
    }
    .hero h1 {
      margin: 0 0 8px;
      font-size: 32px;
    }
    .hero p {
      margin: 0;
      color: #475569;
      line-height: 1.7;
    }
    .notice {
      margin-top: 14px;
      padding: 12px 14px;
      border-radius: 14px;
      background: var(--warm);
      border: 1px solid var(--warm-line);
      color: #8a5a13;
      line-height: 1.6;
      font-size: 14px;
    }
    .metrics {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 14px;
      margin-bottom: 18px;
    }
    .metric-card {
      padding: 18px;
      background: linear-gradient(135deg, #f0fdfa 0%, #f8fafc 100%);
      border-color: #d4f0ea;
    }
    .metric-label {
      color: #475569;
      font-size: 13px;
      margin-bottom: 8px;
    }
    .metric-value {
      font-size: 28px;
      font-weight: 700;
      color: #0f172a;
    }
    .metric-note {
      margin-top: 8px;
      color: #64748b;
      font-size: 13px;
      line-height: 1.5;
    }
    .grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 18px;
    }
    .card {
      padding: 20px;
    }
    .section-title {
      font-size: 18px;
      font-weight: 700;
      margin-bottom: 8px;
    }
    .section-note {
      color: #64748b;
      line-height: 1.6;
      font-size: 14px;
      margin-bottom: 14px;
    }
    .chart-box {
      width: 100%;
      height: 320px;
      margin-bottom: 14px;
    }
    .explanation-box {
      margin-bottom: 14px;
      padding: 14px 16px;
      border-radius: 14px;
      background: #f8fafc;
      border: 1px solid #e5e7eb;
    }
    .explanation-title {
      font-size: 13px;
      font-weight: 700;
      color: #0f172a;
      margin-bottom: 8px;
    }
    .explanation-text {
      color: #475569;
      line-height: 1.7;
      font-size: 14px;
    }
    .explanation-list {
      margin: 10px 0 0;
      padding-left: 18px;
      color: #334155;
      line-height: 1.7;
      font-size: 14px;
    }
    .table-wrap {
      overflow: auto;
      border: 1px solid #e5e7eb;
      border-radius: 14px;
      background: white;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      min-width: 680px;
      font-size: 14px;
      table-layout: fixed;
    }
    thead { background: #f8fafc; }
    th, td {
      padding: 11px 12px;
      border-bottom: 1px solid #e5e7eb;
      text-align: left;
      vertical-align: top;
    }
    tbody tr:hover { background: #fafdfd; }
    .num {
      text-align: right;
      font-variant-numeric: tabular-nums;
    }
    .truncate-col {
      max-width: 0;
    }
    .truncate-text {
      display: block;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }
    .loading, .error {
      padding: 18px;
      border-radius: 14px;
      line-height: 1.7;
    }
    .loading {
      background: #f8fafc;
      border: 1px solid #e5e7eb;
      color: #475569;
    }
    .error {
      background: #fff1f2;
      border: 1px solid #fecdd3;
      color: #9f1239;
    }
    @media (max-width: 1060px) {
      .metrics, .grid {
        grid-template-columns: 1fr;
      }
    }
    @media (max-width: 860px) {
      .shell { grid-template-columns: 1fr; }
      .sidebar {
        position: static;
        height: auto;
        border-right: 0;
        border-bottom: 1px solid var(--line);
      }
      .hero h1 { font-size: 24px; }
    }
  </style>
</head>
<body>
  <div class="shell">
    <aside class="sidebar">
      <div class="brand">智能问数系统</div>
      <div class="subbrand">语义原生智能问数最小实现</div>
      <nav class="nav">
        <a href="/">问数首页</a>
        <a class="active" href="/dashboard">Dashboard</a>
        <a href="/cube-config">Cube 配置</a>
      </nav>
    </aside>
    <main class="main">
      <div class="wrap">
        <section class="hero">
          <h1>语义复用 Dashboard</h1>
          <p>这个页面不重新定义指标，而是直接复用已经存在的 Cube 语义层、Agent tools 和评论证据层。它要证明的不是“又多一个页面”，而是同一套业务语义已经可以同时服务问数、工具和固定分析视图。</p>
          <div class="notice">
            时间提示：这里的“最近 90 天 / 180 天”依然是相对数据集尾日 <strong>2023-09-09</strong> 回看，而不是相对今天计算。
          </div>
        </section>

        <section id="metrics" class="metrics">
          <div class="card loading">正在加载 Dashboard...</div>
        </section>

        <section class="grid">
          <section class="card">
            <div class="section-title">机会商品排行</div>
            <div class="section-note">直接复用 <code>find_opportunity_products</code> 的语义和排序逻辑。</div>
            <div id="opportunity-chart" class="chart-box"></div>
            <div id="opportunity-explanation" class="explanation-box loading">正在加载机会分数解释...</div>
            <div id="opportunity-table" class="table-wrap"></div>
          </section>

          <section class="card">
            <div class="section-title">风险商品排行</div>
            <div class="section-note">直接复用 <code>detect_quality_risk_products</code> 的语义和排序逻辑。</div>
            <div id="risk-chart" class="chart-box"></div>
            <div id="risk-explanation" class="explanation-box loading">正在加载质量风险解释...</div>
            <div id="risk-table" class="table-wrap"></div>
          </section>

          <section class="card">
            <div class="section-title">高频 Pain Points</div>
            <div class="section-note">这里看的不是主观总结，而是从 <code>fact_review_insights</code> 聚合出来的负向 pain points。</div>
            <div id="pain-point-table" class="table-wrap"></div>
          </section>

          <section class="card">
            <div class="section-title">代表性高帮助度差评证据</div>
            <div class="section-note">这里只展示高帮助度负评，方便快速审核系统为什么认为某些商品值得关注。</div>
            <div id="evidence-table" class="table-wrap"></div>
          </section>
        </section>
      </div>
    </main>
  </div>

  <script>
    let opportunityChart = null;
    let riskChart = null;

    function escapeHtml(value) {
      return String(value ?? "")
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#39;");
    }

    function formatValue(value) {
      if (value === null || value === undefined || value === "") return "-";
      const num = Number(value);
      if (!Number.isNaN(num) && String(value).trim() !== "") {
        return Math.abs(num) >= 100 ? num.toFixed(1) : num.toFixed(3).replace(/\\.0+$/, "").replace(/(\\.\\d*?)0+$/, "$1");
      }
      return String(value);
    }

    function shouldTruncateTableCell(key) {
      const normalized = String(key || "").toLowerCase();
      return normalized === "products.title" || normalized === "product_title";
    }

    function buildTable(rows, columns) {
      if (!rows || !rows.length) {
        return '<div class="loading">当前没有数据。</div>';
      }
      const header = columns.map((item) => `<th>${escapeHtml(item.label)}</th>`).join("");
      const body = rows.map((row) => {
        const cells = columns.map((item) => {
          const value = item.render ? item.render(row) : row[item.key];
          const truncate = shouldTruncateTableCell(item.key);
          const klass = [item.numeric ? "num" : "", truncate ? "truncate-col" : ""].filter(Boolean).join(" ");
          const text = formatValue(value);
          const content = truncate
            ? `<span class="truncate-text">${escapeHtml(text)}</span>`
            : escapeHtml(text);
          const titleAttr = truncate ? ` title="${escapeHtml(String(text))}"` : "";
          return `<td class="${klass}"${titleAttr}>${content}</td>`;
        }).join("");
        return `<tr>${cells}</tr>`;
      }).join("");
      return `<table><thead><tr>${header}</tr></thead><tbody>${body}</tbody></table>`;
    }

    function renderMetricCards(payload) {
      const metricsHost = document.getElementById("metrics");
      const opportunityRows = payload.opportunity?.rows || [];
      const riskRows = payload.risk?.rows || [];
      const helpfulRows = payload.helpfulNegativeEvidence || [];
      const painPoints = payload.painPointSummary || [];
      const cards = [
        {
          label: "机会商品样本数",
          value: opportunityRows.length,
          note: payload.opportunity?.scoreBreakdown?.topReason || payload.opportunity?.summary || "来自机会信号排行。",
        },
        {
          label: "风险商品样本数",
          value: riskRows.length,
          note: payload.risk?.scoreBreakdown?.topReason || payload.risk?.summary || "来自质量风险排行。",
        },
        {
          label: "Pain Points 条目",
          value: painPoints.length,
          note: "按负向评论洞察聚合。",
        },
        {
          label: "高帮助度差评证据",
          value: helpfulRows.length,
          note: `当前数据锚点：${payload.anchorDate}`,
        },
      ];
      metricsHost.innerHTML = cards.map((item) => `
        <section class="card metric-card">
          <div class="metric-label">${escapeHtml(item.label)}</div>
          <div class="metric-value">${escapeHtml(item.value)}</div>
          <div class="metric-note">${escapeHtml(item.note)}</div>
        </section>
      `).join("");
    }

    function renderRankChart(hostId, rows, metricKey) {
      const host = document.getElementById(hostId);
      const labels = rows.map((row) => String(row["products.title"] || row["opportunityScores.productId"] || row["productDailyMetrics.productId"] || "-")).slice(0, 8);
      const values = rows.map((row) => Number(row[metricKey] || 0)).slice(0, 8);
      const option = {
        tooltip: { trigger: "axis" },
        grid: { left: 48, right: 18, top: 24, bottom: 72 },
        xAxis: {
          type: "category",
          data: labels,
          axisLabel: { interval: 0, rotate: 26 },
        },
        yAxis: { type: "value" },
        series: [{
          type: "bar",
          itemStyle: { color: hostId === "risk-chart" ? "#b91c1c" : "#0f766e" },
          data: values,
        }],
      };
      const chart = echarts.init(host);
      chart.setOption(option);
      return chart;
    }

    function renderOpportunityExplanation(scoreBreakdown) {
      const host = document.getElementById("opportunity-explanation");
      const breakdown = scoreBreakdown || {};
      if (!breakdown.attached) {
        host.innerHTML = '<div class="explanation-text">当前没有附带机会分数解释。</div>';
        return;
      }
      const topEntity = breakdown.topEntity || {};
      const lines = (breakdown.components || [])
        .filter((item) => item && item.label)
        .map((item) => `<li>${escapeHtml(item.label)}：${escapeHtml(formatValue(item.value))}</li>`)
        .join("");
      host.innerHTML = `
        <div class="explanation-title">当前最高机会商品：${escapeHtml(topEntity.title || topEntity.productId || "-")}</div>
        <div class="explanation-text">${escapeHtml(breakdown.topReason || "未提供机会理由。")}</div>
        ${lines ? `<ul class="explanation-list">${lines}</ul>` : ""}
      `;
    }

    function renderRiskExplanation(scoreBreakdown) {
      const host = document.getElementById("risk-explanation");
      const breakdown = scoreBreakdown || {};
      if (!breakdown.attached) {
        host.innerHTML = '<div class="explanation-text">当前没有附带质量风险解释。</div>';
        return;
      }
      const topEntity = breakdown.topEntity || {};
      const lines = (breakdown.components || [])
        .filter((item) => item && item.label)
        .map((item) => `<li>${escapeHtml(item.label)}：${escapeHtml(formatValue(item.value))}</li>`)
        .join("");
      host.innerHTML = `
        <div class="explanation-title">当前最高风险商品：${escapeHtml(topEntity.title || topEntity.productId || "-")}</div>
        <div class="explanation-text">${escapeHtml(breakdown.topReason || "未提供风险理由。")}</div>
        ${lines ? `<ul class="explanation-list">${lines}</ul>` : ""}
      `;
    }

    async function loadDashboard() {
      try {
        const response = await fetch("/api/dashboard/overview");
        const payload = await response.json();
        if (!response.ok) {
          throw new Error(payload.detail || "dashboard load failed");
        }

        renderMetricCards(payload);

        const opportunityRows = payload.opportunity?.rows || [];
        const riskRows = payload.risk?.rows || [];
        renderOpportunityExplanation(payload.opportunity?.scoreBreakdown);
        renderRiskExplanation(payload.risk?.scoreBreakdown);
        document.getElementById("opportunity-table").innerHTML = buildTable(opportunityRows, [
          { label: "商品", key: "products.title" },
          { label: "价格带", key: "products.priceBand" },
          { label: "机会分数", key: "opportunityScores.overallOpportunityScoreAvg", numeric: true },
          { label: "需求强度", key: "opportunityScores.demandScoreAvg", numeric: true },
          { label: "痛点强度", key: "opportunityScores.painScoreAvg", numeric: true },
          { label: "竞争强度", key: "opportunityScores.competitionScoreAvg", numeric: true },
          { label: "机会理由", key: "opportunityScores.reason" },
        ]);
        document.getElementById("risk-table").innerHTML = buildTable(riskRows, [
          { label: "商品", key: "products.title" },
          { label: "价格带", key: "products.priceBand" },
          { label: "质量风险", key: "productDailyMetrics.qualityRiskScoreAvg", numeric: true },
          { label: "差评率变化", key: "productDailyMetrics.negativeRateChange30dAvg", numeric: true },
          { label: "平均评分", key: "productDailyMetrics.avgRatingAvg", numeric: true },
          { label: "风险理由", key: "qualityRisk.reason" },
        ]);
        document.getElementById("pain-point-table").innerHTML = buildTable(payload.painPointSummary || [], [
          { label: "商品", key: "product_title" },
          { label: "Aspect", key: "aspect" },
          { label: "Pain Point", key: "pain_point" },
          { label: "洞察数", key: "insight_count", numeric: true },
          { label: "高帮助度数", key: "high_helpful_count", numeric: true },
        ]);
        document.getElementById("evidence-table").innerHTML = buildTable(payload.helpfulNegativeEvidence || [], [
          { label: "商品", key: "product_title" },
          { label: "评分", key: "rating", numeric: true },
          { label: "Aspect", key: "aspect" },
          { label: "Pain Point", key: "pain_point" },
          { label: "证据片段", key: "evidence_span" },
          { label: "Helpful", key: "helpful_votes", numeric: true },
        ]);

        opportunityChart = renderRankChart("opportunity-chart", opportunityRows, "opportunityScores.overallOpportunityScoreAvg");
        riskChart = renderRankChart("risk-chart", riskRows, "productDailyMetrics.qualityRiskScoreAvg");
        window.addEventListener("resize", () => {
          if (opportunityChart) opportunityChart.resize();
          if (riskChart) riskChart.resize();
        });
      } catch (error) {
        document.getElementById("metrics").innerHTML = `<div class="card error">加载 Dashboard 失败：${escapeHtml(error.message || String(error))}</div>`;
      }
    }

    loadDashboard();
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    return _render_home_page()


@app.get("/dashboard", response_class=HTMLResponse)
def dashboard() -> str:
    return _render_dashboard_page()


@app.get("/cube-config", response_class=HTMLResponse)
def cube_config() -> str:
    return _render_cube_config_page()


@app.get("/api/dashboard/overview")
def dashboard_overview() -> dict[str, Any]:
    return _dashboard_overview_payload()


@app.get("/api/cube-config/{cube_name}/preview")
def cube_config_preview(cube_name: str) -> dict[str, Any]:
    model = _cube_model_map().get(cube_name)
    if model is None:
        raise HTTPException(status_code=404, detail=f"Cube not found: {cube_name}")

    physical_schema: list[dict[str, Any]] = []
    physical_schema_error: str | None = None
    try:
        physical_schema = _fetch_physical_schema(model["table_schema"], model["table_name"])
    except Exception as exc:
        physical_schema_error = str(exc)

    sample_query = _cube_preview_query(cube_name)
    sample_rows: list[dict[str, Any]] = []
    sample_error: str | None = None
    if sample_query.get("limit", 0):
        result = cube_client.load(sample_query)
        if result.ok:
            sample_rows = _clean_preview_rows(cube_name, _extract_rows(result.payload))
        else:
            sample_error = result.error or "Cube query failed"
    else:
        sample_error = "No preview query configured for this cube."

    return {
        "cube": model,
        "physical_schema": physical_schema,
        "physical_schema_error": physical_schema_error,
        "sample_query": sample_query,
        "sample_rows": sample_rows,
        "sample_error": sample_error,
    }


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/plan")
def plan_question(payload: AskRequest) -> dict[str, Any]:
    try:
        plan = planner.plan(payload.question)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    result = plan.to_dict()
    result["audit"] = renderer.build_audit(plan.intent, plan.query)
    return result


@app.post("/ask")
def ask(payload: AskRequest) -> dict[str, Any]:
    try:
        plan = planner.plan(payload.question)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not payload.execute:
        return renderer.render_plan_only(plan)
    result = cube_client.load(plan.query)
    if not result.ok:
        raise HTTPException(status_code=502, detail=f"Cube query failed: {result.error}")
    rendered = renderer.render_executed(plan, result.payload)
    agent_tool_service.enrich_response(rendered, intent=plan.intent, limit=6)
    return rendered


@app.post("/tools/get-supporting-reviews")
def get_supporting_reviews(payload: SupportingReviewRequest) -> dict[str, Any]:
    rows = evidence_service.fetch_supporting_reviews(
        product_ids=payload.product_ids or None,
        sentiment_label=payload.sentiment_label,
        aspect=payload.aspect,
        pain_point=payload.pain_point,
        days=payload.days,
        limit=payload.limit,
        high_helpful_only=payload.high_helpful_only,
    )
    return {
        "tool": "get_supporting_reviews",
        "rowCount": len(rows),
        "rows": rows,
        "filters": payload.model_dump(),
    }


@app.post("/tools/ask-metric")
def ask_metric_tool(payload: AskMetricToolRequest) -> dict[str, Any]:
    try:
        return agent_tool_service.ask_metric(
            payload.question,
            include_evidence=payload.include_evidence,
            evidence_limit=payload.evidence_limit,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/tools/find-opportunity-products")
def find_opportunity_products_tool(payload: RankedProductsToolRequest) -> dict[str, Any]:
    try:
        return agent_tool_service.find_opportunity_products(
            category=payload.category,
            days=payload.days,
            limit=payload.limit,
            include_evidence=payload.include_evidence,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/tools/detect-quality-risk-products")
def detect_quality_risk_products_tool(payload: RankedProductsToolRequest) -> dict[str, Any]:
    try:
        return agent_tool_service.detect_quality_risk_products(
            category=payload.category,
            days=payload.days,
            limit=payload.limit,
            include_evidence=payload.include_evidence,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/tools/get-model-risk-scores")
def get_model_risk_scores_tool(payload: ModelRiskToolRequest) -> dict[str, Any]:
    try:
        return agent_tool_service.get_model_quality_risk_products(
            category=payload.category,
            limit=payload.limit,
            include_evidence=payload.include_evidence,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/tools/get-training-features")
def get_training_features_tool(payload: TrainingFeaturesRequest) -> dict[str, Any]:
    try:
        result = feature_service.get_training_features(
            category=payload.category,
            days=payload.days,
            limit=payload.limit,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return {
        "tool": "get_training_features",
        "metadata": result.metadata,
        "rowCount": len(result.rows),
        "rows": result.rows,
    }
