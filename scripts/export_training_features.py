from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from services.nlq_api.feature_service import FeatureService


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export training features derived from the semantic layer.")
    parser.add_argument("--category", default="All Beauty")
    parser.add_argument("--days", type=int, default=90)
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--output", default=".local/exports/training_features_all_beauty.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    service = FeatureService()
    result = service.export_training_features_csv(
        output_path=Path(args.output),
        category=args.category,
        days=args.days,
        limit=args.limit,
    )
    print(result.metadata)


if __name__ == "__main__":
    main()
