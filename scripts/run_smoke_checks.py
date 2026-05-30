from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from services.nlq_api.main import app
from services.nlq_api.query_planner import QueryPlanner


def check_files() -> None:
    required = [
        ROOT / "warehouse" / "ingest" / "export_parquet.py",
        ROOT / "warehouse" / "ingest" / "load_postgres.py",
        ROOT / "warehouse" / "ingest" / "build_review_insights.py",
        ROOT / "warehouse" / "marts" / "dim_products.sql",
        ROOT / "warehouse" / "marts" / "fact_review_insights.sql",
        ROOT / "warehouse" / "marts" / "fact_opportunity_scores.sql",
        ROOT / "warehouse" / "marts" / "fact_model_scores.sql",
        ROOT / "cube" / "model" / "products.yml",
        ROOT / "cube" / "model" / "review_insights.yml",
        ROOT / "cube" / "model" / "opportunity_scores.yml",
        ROOT / "cube" / "model" / "model_scores.yml",
        ROOT / "scripts" / "export_training_features.py",
        ROOT / "scripts" / "train_quality_risk_model.py",
        ROOT / "scripts" / "predict_quality_risk_scores.py",
        ROOT / "services" / "nlq_api" / "main.py",
    ]
    for path in required:
        if not path.exists():
            raise SystemExit(f"missing required file: {path}")


def check_golden_questions() -> None:
    planner = QueryPlanner()
    cases = yaml.safe_load((ROOT / "eval" / "golden_questions.yaml").read_text(encoding="utf-8"))
    for case in cases:
        plan = planner.plan(case["question"])
        if plan.intent != case["intent"]:
            raise SystemExit(f"intent mismatch for question {case['question']}")
        if plan.query["measures"][: len(case["measures"])] != case["measures"]:
            raise SystemExit(f"measure mismatch for question {case['question']}")
        if plan.query["dimensions"][: len(case["dimensions"])] != case["dimensions"]:
            raise SystemExit(f"dimension mismatch for question {case['question']}")


def check_api() -> None:
    client = TestClient(app)
    response = client.get("/healthz")
    if response.status_code != 200:
        raise SystemExit("/healthz failed")
    response = client.get("/dashboard")
    if response.status_code != 200:
        raise SystemExit("/dashboard failed")
    response = client.get("/api/dashboard/overview")
    if response.status_code != 200:
        raise SystemExit("/api/dashboard/overview failed")
    payload = response.json()
    for key in ["opportunity", "risk", "painPointSummary", "helpfulNegativeEvidence"]:
        if key not in payload:
            raise SystemExit(f"/api/dashboard/overview missing {key}")
    response = client.get("/api/cube-config/opportunityScores/preview")
    if response.status_code != 200:
        raise SystemExit("/api/cube-config/opportunityScores/preview failed")
    response = client.get("/api/cube-config/modelScores/preview")
    if response.status_code != 200:
        raise SystemExit("/api/cube-config/modelScores/preview failed")
    response = client.post(
        "/ask",
        json={"question": "最近 90 天 Beauty 类目里，哪些价格带评论增长最快？", "execute": False},
    )
    if response.status_code != 200:
        raise SystemExit("/ask failed")
    payload = response.json()
    if payload.get("mode") != "plan":
        raise SystemExit("/ask did not return plan mode")
    if "audit" not in payload:
        raise SystemExit("/ask plan mode missing audit")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    response = client.post(
        "/plan",
        json={"question": "最近 90 天 Beauty 类目里，哪些商品的质量风险信号最高？", "execute": False},
    )
    if response.status_code != 200:
        raise SystemExit("/plan failed")
    payload = response.json()
    if "audit" not in payload:
        raise SystemExit("/plan missing audit")
    response = client.post(
        "/ask",
        json={"question": "最近 90 天 Beauty 类目里，哪些商品的质量风险信号最高？", "execute": True},
    )
    if response.status_code != 200:
        raise SystemExit("/ask execute=true failed")
    payload = response.json()
    if payload.get("mode") != "execute":
        raise SystemExit("/ask execute=true did not return execute mode")
    if payload.get("rowCount", 0) <= 0:
        raise SystemExit("/ask execute=true returned no rows")
    if not payload.get("evidence", {}).get("attached"):
        raise SystemExit("/ask execute=true did not attach evidence")
    if len(payload.get("supportingReviews", [])) <= 0:
        raise SystemExit("/ask execute=true returned no supporting reviews")
    print(json.dumps({"summary": payload["summary"], "rowCount": payload["rowCount"]}, ensure_ascii=False, indent=2))
    response = client.post(
        "/tools/get-supporting-reviews",
        json={"days": 180, "limit": 5, "high_helpful_only": True},
    )
    if response.status_code != 200:
        raise SystemExit("/tools/get-supporting-reviews failed")
    payload = response.json()
    if payload.get("rowCount", 0) <= 0:
        raise SystemExit("/tools/get-supporting-reviews returned no rows")
    response = client.post(
        "/tools/ask-metric",
        json={"question": "最近 90 天 Beauty 类目里，哪些商品的质量风险信号最高？", "include_evidence": True},
    )
    if response.status_code != 200:
        raise SystemExit("/tools/ask-metric failed")
    payload = response.json()
    if payload.get("rowCount", 0) <= 0:
        raise SystemExit("/tools/ask-metric returned no rows")
    response = client.post(
        "/tools/find-opportunity-products",
        json={"category": "Beauty", "days": 90, "limit": 5, "include_evidence": True},
    )
    if response.status_code != 200:
        raise SystemExit("/tools/find-opportunity-products failed")
    payload = response.json()
    if payload.get("rowCount", 0) <= 0:
        raise SystemExit("/tools/find-opportunity-products returned no rows")
    if not payload.get("scoreBreakdown", {}).get("attached"):
        raise SystemExit("/tools/find-opportunity-products missing score breakdown")
    if not payload.get("scoreBreakdown", {}).get("topReason"):
        raise SystemExit("/tools/find-opportunity-products missing top reason")
    response = client.post(
        "/tools/detect-quality-risk-products",
        json={"category": "Beauty", "days": 90, "limit": 5, "include_evidence": True},
    )
    if response.status_code != 200:
        raise SystemExit("/tools/detect-quality-risk-products failed")
    payload = response.json()
    if payload.get("rowCount", 0) <= 0:
        raise SystemExit("/tools/detect-quality-risk-products returned no rows")
    if not payload.get("scoreBreakdown", {}).get("attached"):
        raise SystemExit("/tools/detect-quality-risk-products missing score breakdown")
    if not payload.get("scoreBreakdown", {}).get("topReason"):
        raise SystemExit("/tools/detect-quality-risk-products missing top reason")
    response = client.post(
        "/tools/get-training-features",
        json={"category": "Beauty", "days": 90, "limit": 20},
    )
    if response.status_code != 200:
        raise SystemExit("/tools/get-training-features failed")
    payload = response.json()
    if payload.get("rowCount", 0) <= 0:
        raise SystemExit("/tools/get-training-features returned no rows")
    if "metadata" not in payload:
        raise SystemExit("/tools/get-training-features missing metadata")
    response = client.post(
        "/tools/get-model-risk-scores",
        json={"category": "Beauty", "limit": 5, "include_evidence": True},
    )
    if response.status_code != 200:
        raise SystemExit("/tools/get-model-risk-scores failed")
    payload = response.json()
    if payload.get("rowCount", 0) <= 0:
        raise SystemExit("/tools/get-model-risk-scores returned no rows")
    if not payload.get("scoreBreakdown", {}).get("attached"):
        raise SystemExit("/tools/get-model-risk-scores missing score breakdown")


def main() -> None:
    check_files()
    check_golden_questions()
    check_api()
    print("smoke checks passed")


if __name__ == "__main__":
    main()
