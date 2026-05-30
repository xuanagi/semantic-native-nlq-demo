from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, average_precision_score, precision_score, recall_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from services.ml.quality_risk_model import (  # noqa: E402
    DEFAULT_FUTURE_NEGATIVE_RATE_THRESHOLD,
    DEFAULT_FUTURE_RATING_DELTA_THRESHOLD,
    DEFAULT_SAMPLE_MOD,
    MODEL_NAME,
    build_training_bundle,
    fetch_training_frame,
    save_model_artifact,
    split_train_valid,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a LightGBM model for future 30-day quality risk prediction.")
    parser.add_argument("--category", default="All Beauty")
    parser.add_argument("--sample-mod", type=int, default=DEFAULT_SAMPLE_MOD)
    parser.add_argument("--future-negative-threshold", type=float, default=DEFAULT_FUTURE_NEGATIVE_RATE_THRESHOLD)
    parser.add_argument("--future-rating-threshold", type=float, default=DEFAULT_FUTURE_RATING_DELTA_THRESHOLD)
    parser.add_argument("--output-dir", default=".local/models")
    parser.add_argument("--model-version", default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_version = args.model_version or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    frame = fetch_training_frame(
        category=args.category,
        sample_mod=args.sample_mod,
        future_negative_rate_threshold=args.future_negative_threshold,
        future_rating_delta_threshold=args.future_rating_threshold,
    )
    bundle = build_training_bundle(frame)
    x_train, x_valid, y_train, y_valid = split_train_valid(bundle)

    model = LGBMClassifier(
        objective="binary",
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbose=-1,
    )
    model.fit(x_train, y_train)

    valid_proba = model.predict_proba(x_valid)[:, 1]
    valid_pred = (valid_proba >= 0.5).astype(int)
    metrics = {
        "train_rows": int(len(x_train)),
        "valid_rows": int(len(x_valid)),
        "positive_rate_train": float(y_train.mean()),
        "positive_rate_valid": float(y_valid.mean()),
        "roc_auc": float(roc_auc_score(y_valid, valid_proba)),
        "average_precision": float(average_precision_score(y_valid, valid_proba)),
        "accuracy": float(accuracy_score(y_valid, valid_pred)),
        "precision": float(precision_score(y_valid, valid_pred, zero_division=0)),
        "recall": float(recall_score(y_valid, valid_pred, zero_division=0)),
        "category": args.category,
        "sample_mod": args.sample_mod,
        "future_negative_threshold": args.future_negative_threshold,
        "future_rating_threshold": args.future_rating_threshold,
    }

    output_dir = Path(args.output_dir)
    artifact_path = output_dir / f"{MODEL_NAME}_{model_version}.joblib"
    save_model_artifact(
        output_path=artifact_path,
        model=model,
        feature_columns=list(x_train.columns),
        metrics=metrics,
        model_name=MODEL_NAME,
        model_version=model_version,
    )

    meta_path = output_dir / f"{MODEL_NAME}_{model_version}.json"
    meta_path.write_text(
        json.dumps(
            {
                "model_name": MODEL_NAME,
                "model_version": model_version,
                "artifact_path": str(artifact_path),
                "metrics": metrics,
                "feature_columns": list(x_train.columns),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps({"artifact_path": str(artifact_path), "meta_path": str(meta_path), "metrics": metrics}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
