from __future__ import annotations

import json
from pathlib import Path

import yaml

from services.nlq_api.cube_client import CubeClient
from services.nlq_api.query_planner import QueryPlanner


def main() -> None:
    planner = QueryPlanner()
    client = CubeClient()
    cases = yaml.safe_load(Path("eval/golden_questions.yaml").read_text(encoding="utf-8"))
    for case in cases[:2]:
        plan = planner.plan(case["question"])
        result = client.load(plan.query)
        if not result.ok:
            raise SystemExit(f"cube execution failed for {case['question']}: {result.error}")
        if "annotation" not in result.payload:
            raise SystemExit(f"missing annotation for {case['question']}")
        print(
            json.dumps(
                {
                    "question": case["question"],
                    "intent": plan.intent,
                    "query": plan.query,
                    "data_rows": len(result.payload.get("data", [])),
                },
                ensure_ascii=False,
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
