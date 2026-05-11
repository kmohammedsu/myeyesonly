from __future__ import annotations

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pole_inspection.modeling import promotion


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Promote the best tuned search result into model_training.json."
    )
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--search-dir", type=Path, default=None)
    source_group.add_argument("--summary-path", type=Path, default=None)
    parser.add_argument(
        "--config-path",
        type=Path,
        default=promotion.DEFAULT_MODEL_TRAINING_CONFIG,
    )
    parser.add_argument(
        "--promotion-output-root",
        type=Path,
        default=promotion.DEFAULT_PROMOTION_OUTPUT_ROOT,
    )
    args = parser.parse_args()

    result = promotion.promote_search_result(
        search_dir=args.search_dir,
        summary_path=args.summary_path,
        config_path=args.config_path,
        promotion_output_root=args.promotion_output_root,
    )
    print(f"model defaults promoted in {result['config_path']}")
    print(f"promotion artifacts written to {result['run_directory']}")


if __name__ == "__main__":
    main()
