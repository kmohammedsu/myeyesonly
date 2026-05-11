from __future__ import annotations

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pole_inspection.modeling import promotion, train as modeling, tuning
from src.pole_inspection.workflows import annual_refresh


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the annual pole inspection workflow from pipeline through final model artifacts."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=annual_refresh.run_full_pipeline.extraction.DEFAULT_ROOT,
    )
    parser.add_argument(
        "--modeling-output",
        type=Path,
        default=annual_refresh.run_full_pipeline.modeling_features.DEFAULT_OUTPUT,
    )
    parser.add_argument("--mode", choices=["tune", "train"], default="tune")
    parser.add_argument("--feature-set", default=None)
    parser.add_argument("--search-output-root", type=Path, default=tuning.DEFAULT_SEARCH_OUTPUT_ROOT)
    parser.add_argument("--model-output-root", type=Path, default=modeling.DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--annual-output-root",
        type=Path,
        default=annual_refresh.DEFAULT_ANNUAL_OUTPUT_ROOT,
    )
    parser.add_argument(
        "--promotion-output-root",
        type=Path,
        default=promotion.DEFAULT_PROMOTION_OUTPUT_ROOT,
    )
    parser.add_argument(
        "--config-path",
        type=Path,
        default=promotion.DEFAULT_MODEL_TRAINING_CONFIG,
    )
    parser.add_argument("--iterations", type=int, default=tuning.DEFAULT_SEARCH_ITERATIONS)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--min-precision", type=float, default=None)
    parser.add_argument("--threshold-min", type=float, default=tuning.DEFAULT_THRESHOLD_MIN)
    parser.add_argument("--threshold-max", type=float, default=tuning.DEFAULT_THRESHOLD_MAX)
    parser.add_argument("--threshold-step", type=float, default=tuning.DEFAULT_THRESHOLD_STEP)
    parser.add_argument("--time-column", default=modeling.DEFAULT_TIME_COLUMN)
    parser.add_argument("--validation-year", type=int, default=None)
    parser.add_argument("--test-year", type=int, default=None)
    parser.add_argument(
        "--promote-best",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--write-shap",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--top-n-shap", type=int, default=10)
    args = parser.parse_args()

    result = annual_refresh.run_annual_refresh(
        root=args.root,
        modeling_output=args.modeling_output,
        mode=args.mode,
        feature_set_name=args.feature_set,
        search_output_root=args.search_output_root,
        model_output_root=args.model_output_root,
        annual_output_root=args.annual_output_root,
        promotion_output_root=args.promotion_output_root,
        config_path=args.config_path,
        iterations=args.iterations,
        random_state=args.random_state,
        min_precision=args.min_precision,
        threshold_min=args.threshold_min,
        threshold_max=args.threshold_max,
        threshold_step=args.threshold_step,
        time_column=args.time_column,
        validation_year=args.validation_year,
        test_year=args.test_year,
        promote_best=args.promote_best,
        write_shap=args.write_shap,
        top_n_shap=args.top_n_shap,
    )
    print(f"annual refresh artifacts written to {result['run_directory']}")
    print(f"summary written to {result['summary_path']}")
    print(f"final model artifacts written to {result['training_result']['model_run_dir']}")


if __name__ == "__main__":
    main()
