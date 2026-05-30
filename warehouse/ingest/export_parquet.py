from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from datasets import Dataset


ROOT = Path(__file__).resolve().parents[2]
RAW_ROOT = ROOT / "data" / "raw" / "amazon_reviews_2023"
REVIEW_ARROW = next(RAW_ROOT.glob("raw_review_All_Beauty/**/amazon-reviews-2023-full.arrow"))
META_ARROW = next(RAW_ROOT.glob("raw_meta_All_Beauty/**/amazon-reviews-2023-full.arrow"))
REVIEW_PARQUET = RAW_ROOT / "all_beauty_reviews.parquet"
META_PARQUET = RAW_ROOT / "all_beauty_meta.parquet"


def _jsonify(value: object) -> str | None:
    if value is None:
        return None
    return json.dumps(value, ensure_ascii=False)


def _timestamp_to_iso(ts_ms: int | None) -> str | None:
    if ts_ms is None:
        return None
    return datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc).isoformat()


def _timestamp_to_date(ts_ms: int | None) -> str | None:
    if ts_ms is None:
        return None
    return datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc).date().isoformat()


def export_reviews() -> Path:
    ds = Dataset.from_file(str(REVIEW_ARROW))
    ds = ds.map(
        lambda batch: {
            "source_dataset": ["raw_review_All_Beauty"] * len(batch["asin"]),
            "images_json": [_jsonify(v) for v in batch["images"]],
            "timestamp_ms": batch["timestamp"],
            "review_ts": [_timestamp_to_iso(v) for v in batch["timestamp"]],
            "review_date": [_timestamp_to_date(v) for v in batch["timestamp"]],
        },
        batched=True,
        desc="normalize raw_review_All_Beauty",
    )
    ds = ds.select_columns(
        [
            "source_dataset",
            "rating",
            "title",
            "text",
            "images_json",
            "asin",
            "parent_asin",
            "user_id",
            "timestamp_ms",
            "review_ts",
            "review_date",
            "helpful_vote",
            "verified_purchase",
        ]
    )
    ds.to_parquet(str(REVIEW_PARQUET))
    return REVIEW_PARQUET


def export_meta() -> Path:
    ds = Dataset.from_file(str(META_ARROW))
    ds = ds.map(
        lambda batch: {
            "source_dataset": ["raw_meta_All_Beauty"] * len(batch["parent_asin"]),
            "features_json": [_jsonify(v) for v in batch["features"]],
            "description_json": [_jsonify(v) for v in batch["description"]],
            "images_json": [_jsonify(v) for v in batch["images"]],
            "videos_json": [_jsonify(v) for v in batch["videos"]],
            "categories_json": [_jsonify(v) for v in batch["categories"]],
            "details_json": [_jsonify(v) for v in batch["details"]],
            "bought_together_json": [_jsonify(v) for v in batch["bought_together"]],
        },
        batched=True,
        desc="normalize raw_meta_All_Beauty",
    )
    ds = ds.select_columns(
        [
            "source_dataset",
            "main_category",
            "title",
            "average_rating",
            "rating_number",
            "features_json",
            "description_json",
            "price",
            "images_json",
            "videos_json",
            "store",
            "categories_json",
            "details_json",
            "parent_asin",
            "bought_together_json",
            "subtitle",
            "author",
        ]
    )
    ds.to_parquet(str(META_PARQUET))
    return META_PARQUET


def main() -> None:
    review_path = export_reviews()
    meta_path = export_meta()
    print(f"exported reviews parquet -> {review_path}")
    print(f"exported meta parquet -> {meta_path}")


if __name__ == "__main__":
    main()

