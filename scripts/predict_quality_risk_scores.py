from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from services.ml.quality_risk_model import (  # noqa: E402
    MODEL_NAME,
    TARGET_NAME,
    align_feature_matrix,
    build_prediction_reason,
    ensure_model_scores_table,
    fetch_inference_frame,
    load_model_artifact,
    persist_model_scores,
    prepare_feature_matrix,
)
from services.nlq_api.config import settings  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate model-based quality risk scores and persist them into Postgres.")
    parser.add_argument("--artifact", default="")
    parser.add_argument("--category", default="All Beauty")
    parser.add_argument("--anchor-date", default=settings.dataset_anchor_date.isoformat())
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    artifact_path = Path(args.artifact) if args.artifact else _latest_artifact_path()
    artifact = load_model_artifact(artifact_path)
    frame = fetch_inference_frame(category=args.category, anchor_date=args.anchor_date)
    features = prepare_feature_matrix(frame)
    aligned = align_feature_matrix(features, artifact["feature_columns"])
    probabilities = artifact["model"].predict_proba(aligned)[:, 1]

    output = frame.copy()
    output["anchor_date"] = args.anchor_date
    output["model_name"] = artifact.get("model_name", MODEL_NAME)
    output["model_version"] = artifact["model_version"]
    output["target_name"] = artifact.get("target_name", TARGET_NAME)
    output["risk_probability"] = probabilities
    output["risk_label"] = output["risk_probability"] >= 0.5
    output["reason"] = output.apply(build_prediction_reason, axis=1)
    output = output[
        [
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
    ]

    ensure_model_scores_table()
    persist_model_scores(output)
    print(
        json.dumps(
            {
                "row_count": int(len(output)),
                "model_name": output["model_name"].iloc[0] if len(output) else MODEL_NAME,
                "model_version": output["model_version"].iloc[0] if len(output) else artifact["model_version"],
                "anchor_date": args.anchor_date,
                "positive_predictions": int(output["risk_label"].sum()) if len(output) else 0,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def _latest_artifact_path() -> Path:
    model_dir = ROOT / ".local" / "models"
    candidates = sorted(model_dir.glob(f"{MODEL_NAME}_*.joblib"))
    if not candidates:
        raise FileNotFoundError("No trained model artifact found under .local/models")
    return candidates[-1]


if __name__ == "__main__":
    main()
