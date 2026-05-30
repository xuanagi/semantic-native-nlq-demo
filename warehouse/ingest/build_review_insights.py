from __future__ import annotations

import argparse
import os
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import psycopg
from psycopg.rows import dict_row


ROOT = Path(__file__).resolve().parents[2]
MART_ROOT = ROOT / "warehouse" / "marts"
DEFAULT_MODEL_NAME = os.getenv("REVIEW_INSIGHTS_MODEL_NAME", "heuristic_review_insights")
DEFAULT_MODEL_VERSION = os.getenv("REVIEW_INSIGHTS_MODEL_VERSION", "v1")
DEFAULT_ANCHOR_DATE = date.fromisoformat(os.getenv("DATASET_ANCHOR_DATE", "2023-09-09"))
DEFAULT_LOOKBACK_DAYS = int(os.getenv("REVIEW_INSIGHTS_LOOKBACK_DAYS", "180"))
DEFAULT_HELPFUL_THRESHOLD = int(os.getenv("REVIEW_INSIGHTS_HELPFUL_THRESHOLD", "5"))

NEGATIVE_HINTS = {
    "awful",
    "bad",
    "broke",
    "broken",
    "cheap",
    "cracked",
    "damaged",
    "defective",
    "disappointed",
    "dry",
    "irritated",
    "irritating",
    "itchy",
    "leak",
    "leaked",
    "messy",
    "missing",
    "poor",
    "rash",
    "sticky",
    "terrible",
    "waste",
    "weak",
}
POSITIVE_HINTS = {
    "amazing",
    "easy",
    "effective",
    "gentle",
    "good",
    "great",
    "helpful",
    "love",
    "perfect",
    "soft",
    "works",
}
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|[\r\n]+")


@dataclass(frozen=True)
class InsightRule:
    aspect: str
    pain_point: str
    keywords: tuple[str, ...]


INSIGHT_RULES: tuple[InsightRule, ...] = (
    InsightRule("packaging", "leaking_or_broken", ("leak", "leaked", "broken", "cracked", "damaged", "spill")),
    InsightRule("delivery", "shipping_issue", ("shipping", "arrived", "delivery", "late", "box", "package")),
    InsightRule("skin_reaction", "irritation_or_rash", ("rash", "itchy", "burn", "burning", "irritated", "reaction")),
    InsightRule("scent", "smell_issue", ("smell", "odor", "fragrance", "perfume", "scent")),
    InsightRule("texture", "sticky_or_greasy", ("sticky", "greasy", "oily", "thick", "watery")),
    InsightRule("effectiveness", "does_not_work", ("didn't work", "doesn't work", "not work", "useless", "waste")),
    InsightRule("quality", "defective_or_low_quality", ("defective", "cheap", "poor quality", "broke", "weak")),
    InsightRule("value", "too_expensive", ("expensive", "overpriced", "waste of money", "too much")),
)


def get_conninfo() -> str:
    host = os.getenv("POSTGRES_HOST", "127.0.0.1")
    port = os.getenv("POSTGRES_PORT", "15432")
    db = os.getenv("POSTGRES_DB", "semantic_demo")
    user = os.getenv("POSTGRES_USER", "postgres")
    password = os.getenv("POSTGRES_PASSWORD", "postgres")
    return f"host={host} port={port} dbname={db} user={user} password={password}"


def execute_sql_file(conn: psycopg.Connection[Any], path: Path) -> None:
    sql = path.read_text(encoding="utf-8")
    with conn.cursor() as cur:
        cur.execute(sql)
    conn.commit()


def normalize_text(text: str) -> str:
    lowered = (text or "").lower().strip()
    lowered = lowered.replace("\x00", " ")
    lowered = re.sub(r"\s+", " ", lowered)
    return lowered


def infer_sentiment(rating: int | float | None, text: str) -> str:
    rating_value = int(rating or 0)
    normalized = normalize_text(text)
    negative_hits = sum(1 for token in NEGATIVE_HINTS if token in normalized)
    positive_hits = sum(1 for token in POSITIVE_HINTS if token in normalized)

    if rating_value <= 2:
        return "negative"
    if rating_value >= 4 and negative_hits == 0:
        return "positive"
    if negative_hits > positive_hits:
        return "negative"
    if positive_hits > negative_hits:
        return "positive"
    if rating_value == 3:
        return "mixed"
    return "neutral"


def extract_evidence_span(text: str, matched_keyword: str | None) -> str:
    raw_text = (text or "").strip()
    if not raw_text:
        return ""
    sentences = [item.strip() for item in SENTENCE_SPLIT_RE.split(raw_text) if item.strip()]
    if not sentences:
        return raw_text[:240]
    if matched_keyword:
        keyword = matched_keyword.lower()
        for sentence in sentences:
            if keyword in sentence.lower():
                return sentence[:240]
    return sentences[0][:240]


def infer_aspect_and_pain_point(text: str, sentiment_label: str) -> tuple[str, str, str]:
    normalized = normalize_text(text)
    for rule in INSIGHT_RULES:
        for keyword in rule.keywords:
            if keyword in normalized:
                return rule.aspect, rule.pain_point, extract_evidence_span(text, keyword)
    if sentiment_label == "negative":
        return "general", "general_dissatisfaction", extract_evidence_span(text, None)
    if sentiment_label == "positive":
        return "general", "positive_feedback", extract_evidence_span(text, None)
    return "general", "mixed_feedback", extract_evidence_span(text, None)


def select_candidate_reviews(
    conn: psycopg.Connection[Any],
    *,
    since_date: date,
    min_helpful_votes: int,
    model_name: str,
    model_version: str,
    product_ids: list[str],
    limit: int | None,
) -> list[dict[str, Any]]:
    conditions = [
        "existing.review_id IS NULL",
        "COALESCE(r.review_text, '') <> ''",
        "(r.review_date >= %(since_date)s OR r.helpful_votes >= %(min_helpful_votes)s",
    ]
    if product_ids:
        conditions[-1] += " OR r.product_id = ANY(%(product_ids)s)"
    conditions[-1] += ")"

    sql = f"""
        SELECT
            r.review_id,
            r.product_id,
            r.review_date,
            r.rating,
            r.review_title,
            r.review_text,
            r.verified_purchase,
            r.helpful_votes
        FROM mart.fact_reviews r
        LEFT JOIN mart.fact_review_insights existing
          ON existing.review_id = r.review_id
         AND existing.model_name = %(model_name)s
         AND existing.model_version = %(model_version)s
        WHERE {" AND ".join(conditions)}
        ORDER BY
            CASE WHEN r.helpful_votes >= %(min_helpful_votes)s THEN 0 ELSE 1 END,
            r.helpful_votes DESC,
            r.review_date DESC NULLS LAST
    """
    if limit is not None and limit > 0:
        sql += " LIMIT %(limit)s"

    params: dict[str, Any] = {
        "since_date": since_date,
        "min_helpful_votes": min_helpful_votes,
        "model_name": model_name,
        "model_version": model_version,
        "product_ids": product_ids,
        "limit": limit,
    }
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(sql, params)
        return list(cur.fetchall())


def build_insight_row(review: dict[str, Any], *, model_name: str, model_version: str, helpful_threshold: int) -> dict[str, Any]:
    sentiment_label = infer_sentiment(review.get("rating"), review.get("review_text") or review.get("review_title") or "")
    aspect, pain_point, evidence_span = infer_aspect_and_pain_point(review.get("review_text") or review.get("review_title") or "", sentiment_label)
    return {
        "review_id": review["review_id"],
        "product_id": review["product_id"],
        "review_date": review.get("review_date"),
        "sentiment_label": sentiment_label,
        "aspect": aspect,
        "pain_point": pain_point,
        "evidence_span": evidence_span,
        "is_high_helpful": int(review.get("helpful_votes") or 0) >= helpful_threshold,
        "is_verified_purchase": bool(review.get("verified_purchase") or False),
        "model_name": model_name,
        "model_version": model_version,
        "processed_at": datetime.now(timezone.utc),
    }


def upsert_insights(conn: psycopg.Connection[Any], rows: list[dict[str, Any]]) -> int:
    if not rows:
        return 0
    sql = """
        INSERT INTO mart.fact_review_insights (
            review_id,
            product_id,
            review_date,
            sentiment_label,
            aspect,
            pain_point,
            evidence_span,
            is_high_helpful,
            is_verified_purchase,
            model_name,
            model_version,
            processed_at
        )
        VALUES (
            %(review_id)s,
            %(product_id)s,
            %(review_date)s,
            %(sentiment_label)s,
            %(aspect)s,
            %(pain_point)s,
            %(evidence_span)s,
            %(is_high_helpful)s,
            %(is_verified_purchase)s,
            %(model_name)s,
            %(model_version)s,
            %(processed_at)s
        )
        ON CONFLICT (review_id, model_name, model_version)
        DO UPDATE SET
            product_id = EXCLUDED.product_id,
            review_date = EXCLUDED.review_date,
            sentiment_label = EXCLUDED.sentiment_label,
            aspect = EXCLUDED.aspect,
            pain_point = EXCLUDED.pain_point,
            evidence_span = EXCLUDED.evidence_span,
            is_high_helpful = EXCLUDED.is_high_helpful,
            is_verified_purchase = EXCLUDED.is_verified_purchase,
            processed_at = EXCLUDED.processed_at
    """
    with conn.cursor() as cur:
        cur.executemany(sql, rows)
    conn.commit()
    return len(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build heuristic review insights for high-value review subsets.")
    parser.add_argument("--since-date", default=(DEFAULT_ANCHOR_DATE - timedelta(days=DEFAULT_LOOKBACK_DAYS - 1)).isoformat())
    parser.add_argument("--min-helpful-votes", type=int, default=DEFAULT_HELPFUL_THRESHOLD)
    parser.add_argument("--product-id", action="append", dest="product_ids", default=[])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--model-version", default=DEFAULT_MODEL_VERSION)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    since_date = date.fromisoformat(args.since_date)
    with psycopg.connect(get_conninfo(), autocommit=False) as conn:
        execute_sql_file(conn, MART_ROOT / "fact_review_insights.sql")
        reviews = select_candidate_reviews(
            conn,
            since_date=since_date,
            min_helpful_votes=args.min_helpful_votes,
            model_name=args.model_name,
            model_version=args.model_version,
            product_ids=args.product_ids,
            limit=args.limit,
        )
        insight_rows = [
            build_insight_row(
                review,
                model_name=args.model_name,
                model_version=args.model_version,
                helpful_threshold=args.min_helpful_votes,
            )
            for review in reviews
        ]
        processed = upsert_insights(conn, insight_rows)
    print(
        {
            "processed": processed,
            "since_date": since_date.isoformat(),
            "min_helpful_votes": args.min_helpful_votes,
            "product_ids": args.product_ids,
            "model_name": args.model_name,
            "model_version": args.model_version,
        }
    )


if __name__ == "__main__":
    main()
