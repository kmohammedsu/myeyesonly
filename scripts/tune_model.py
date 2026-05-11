from __future__ import annotations

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pole_inspection.modeling import tuning


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a recall-first random hyperparameter search for the pole rejection model."
    )
    parser.add_argument("--input", type=Path, default=tuning.DEFAULT_INPUT)
    parser.add_argument("--feature-set", default=None)
    parser.add_argument("--search-output-root", type=Path, default=tuning.DEFAULT_SEARCH_OUTPUT_ROOT)
    parser.add_argument("--model-output-root", type=Path, default=tuning.DEFAULT_MODEL_OUTPUT_ROOT)
    parser.add_argument("--iterations", type=int, default=tuning.DEFAULT_SEARCH_ITERATIONS)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--min-precision", type=float, default=None)
    parser.add_argument("--threshold-min", type=float, default=tuning.DEFAULT_THRESHOLD_MIN)
    parser.add_argument("--threshold-max", type=float, default=tuning.DEFAULT_THRESHOLD_MAX)
    parser.add_argument("--threshold-step", type=float, default=tuning.DEFAULT_THRESHOLD_STEP)
    parser.add_argument("--time-column", default="year")
    parser.add_argument("--validation-year", type=int, default=None)
    parser.add_argument("--test-year", type=int, default=None)
    parser.add_argument("--search-only", action="store_true")
    parser.add_argument("--no-shap", action="store_true")
    parser.add_argument("--top-n-shap", type=int, default=15)
    args = parser.parse_args()

    result = tuning.run_recall_search(
        input_path=args.input,
        search_output_root=args.search_output_root,
        model_output_root=args.model_output_root,
        feature_set_name=args.feature_set,
        iterations=args.iterations,
        random_state=args.random_state,
        min_precision=args.min_precision,
        threshold_min=args.threshold_min,
        threshold_max=args.threshold_max,
        threshold_step=args.threshold_step,
        time_column=args.time_column,
        validation_year=args.validation_year,
        test_year=args.test_year,
        train_best_model=not args.search_only,
        write_shap=not args.no_shap,
        top_n_shap=args.top_n_shap,
    )

    best = result["best_candidate"]
    print(f"search artifacts written to {result['search_dir']}")
    print(
        "best validation recall: "
        f"{best['validation']['recall']:.4f} at threshold {best['selected_threshold']:.4f}"
    )
    if result.get("best_model_run_dir"):
        print(f"best model artifacts written to {result['best_model_run_dir']}")


if __name__ == "__main__":
    main()
