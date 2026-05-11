from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from scripts import run_full_pipeline
from src.pole_inspection.modeling import promotion, train as modeling, tuning
from src.pole_inspection.utils.policy_helpers import config_fingerprint, git_provenance


DEFAULT_ANNUAL_OUTPUT_ROOT = Path("artifacts/annual_refreshes")
ANNUAL_MANIFEST_FILE = "annual_refresh_manifest.json"
ANNUAL_SUMMARY_FILE = "annual_refresh_summary.json"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_safe(value):
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item"):
        try:
            return value.item()
        except ValueError:
            return str(value)
    return value


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=_json_safe)


def _make_run_dir(output_root: Path) -> Path:
    output_root.mkdir(parents=True, exist_ok=True)
    run_name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = output_root / run_name
    counter = 1
    while run_dir.exists():
        run_dir = output_root / f"{run_name}_{counter}"
        counter += 1
    run_dir.mkdir()
    return run_dir


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_model_training_defaults(config_path: Path) -> dict:
    payload = _read_json(config_path)
    if "model_training_defaults" not in payload:
        raise KeyError(f"model_training_defaults missing from {config_path}")
    return payload["model_training_defaults"]


def run_pipeline_step(
    root: Path = run_full_pipeline.extraction.DEFAULT_ROOT,
    modeling_output: Path = run_full_pipeline.modeling_features.DEFAULT_OUTPUT,
) -> dict:
    """Run the data pipeline through model-ready table creation."""
    run_full_pipeline.run(
        root=root,
        modeling_output=modeling_output,
    )
    return {
        "root": str(root),
        "modeling_output_path": str(modeling_output),
        "pipeline_manifest_path": str(Path("artifacts/run_manifest.json")),
        "pipeline_validation_report_path": str(Path("artifacts/validation_report.json")),
    }


def run_tuning_step(
    input_path: Path,
    feature_set_name: str | None = None,
    search_output_root: Path = tuning.DEFAULT_SEARCH_OUTPUT_ROOT,
    iterations: int = tuning.DEFAULT_SEARCH_ITERATIONS,
    random_state: int = 42,
    min_precision: float | None = None,
    threshold_min: float = tuning.DEFAULT_THRESHOLD_MIN,
    threshold_max: float = tuning.DEFAULT_THRESHOLD_MAX,
    threshold_step: float = tuning.DEFAULT_THRESHOLD_STEP,
    time_column: str = modeling.DEFAULT_TIME_COLUMN,
    validation_year: int | None = None,
    test_year: int | None = None,
) -> dict:
    """Run the recall-first search without training the final model yet."""
    return tuning.run_recall_search(
        input_path=input_path,
        search_output_root=search_output_root,
        feature_set_name=feature_set_name,
        iterations=iterations,
        random_state=random_state,
        min_precision=min_precision,
        threshold_min=threshold_min,
        threshold_max=threshold_max,
        threshold_step=threshold_step,
        time_column=time_column,
        validation_year=validation_year,
        test_year=test_year,
        train_best_model=False,
        write_shap=False,
    )


def promote_tuning_result_step(
    search_dir: Path,
    config_path: Path = promotion.DEFAULT_MODEL_TRAINING_CONFIG,
    promotion_output_root: Path = promotion.DEFAULT_PROMOTION_OUTPUT_ROOT,
) -> dict:
    """Promote the best tuned search result into model_training.json."""
    return promotion.promote_search_result(
        search_dir=search_dir,
        config_path=config_path,
        promotion_output_root=promotion_output_root,
    )


def train_model_step(
    input_path: Path,
    feature_set_name: str | None = None,
    model_output_root: Path = modeling.DEFAULT_OUTPUT_ROOT,
    config_path: Path = promotion.DEFAULT_MODEL_TRAINING_CONFIG,
    random_state: int = 42,
    threshold: float | None = None,
    xgb_params: dict | None = None,
    write_shap: bool = True,
    top_n_shap: int = 10,
    time_column: str = modeling.DEFAULT_TIME_COLUMN,
    validation_year: int | None = None,
    test_year: int | None = None,
) -> dict:
    """Train one final model run using either promoted or explicitly supplied params."""
    resolved_threshold = threshold
    resolved_params = dict(xgb_params) if xgb_params is not None else None
    if resolved_threshold is None or resolved_params is None:
        defaults = _load_model_training_defaults(config_path)
        if resolved_threshold is None:
            resolved_threshold = float(defaults["threshold"])
        if resolved_params is None:
            resolved_params = dict(defaults["xgboost_params"])

    run_dir = modeling.run_baseline_model(
        input_path=input_path,
        output_root=model_output_root,
        feature_set_name=feature_set_name,
        random_state=random_state,
        threshold=float(resolved_threshold),
        xgb_params=resolved_params,
        write_shap=write_shap,
        top_n_shap=top_n_shap,
        time_column=time_column,
        validation_year=validation_year,
        test_year=test_year,
    )
    plot_paths = modeling.write_model_run_visualizations(run_dir)
    return {
        "model_run_dir": str(run_dir),
        "plot_paths": [str(path) for path in plot_paths],
        "threshold": float(resolved_threshold),
        "xgb_params": resolved_params,
    }


def run_annual_refresh(
    root: Path = run_full_pipeline.extraction.DEFAULT_ROOT,
    modeling_output: Path = run_full_pipeline.modeling_features.DEFAULT_OUTPUT,
    mode: str = "tune",
    feature_set_name: str | None = None,
    search_output_root: Path = tuning.DEFAULT_SEARCH_OUTPUT_ROOT,
    model_output_root: Path = modeling.DEFAULT_OUTPUT_ROOT,
    annual_output_root: Path = DEFAULT_ANNUAL_OUTPUT_ROOT,
    promotion_output_root: Path = promotion.DEFAULT_PROMOTION_OUTPUT_ROOT,
    config_path: Path = promotion.DEFAULT_MODEL_TRAINING_CONFIG,
    iterations: int = tuning.DEFAULT_SEARCH_ITERATIONS,
    random_state: int = 42,
    min_precision: float | None = None,
    threshold_min: float = tuning.DEFAULT_THRESHOLD_MIN,
    threshold_max: float = tuning.DEFAULT_THRESHOLD_MAX,
    threshold_step: float = tuning.DEFAULT_THRESHOLD_STEP,
    time_column: str = modeling.DEFAULT_TIME_COLUMN,
    validation_year: int | None = None,
    test_year: int | None = None,
    promote_best: bool = True,
    write_shap: bool = True,
    top_n_shap: int = 10,
) -> dict:
    """Run the annual workflow: pipeline, optional tuning/promotion, and final model artifacts."""
    if mode not in {"tune", "train"}:
        raise ValueError("mode must be 'tune' or 'train'.")

    run_dir = _make_run_dir(annual_output_root)
    summary_path = run_dir / ANNUAL_SUMMARY_FILE
    manifest_path = run_dir / ANNUAL_MANIFEST_FILE
    manifest = {
        "run_directory": str(run_dir),
        "started_at_utc": _utc_now_iso(),
        "status": "running",
        "mode": mode,
        "promote_best": bool(promote_best),
        "feature_set_name": feature_set_name,
        "root": str(root),
        "modeling_output": str(modeling_output),
        "config_path": str(config_path),
        "settings": {
            "iterations": int(iterations),
            "random_state": int(random_state),
            "min_precision": min_precision,
            "threshold_min": float(threshold_min),
            "threshold_max": float(threshold_max),
            "threshold_step": float(threshold_step),
            "time_column": time_column,
            "validation_year": validation_year,
            "test_year": test_year,
            "write_shap": bool(write_shap),
            "top_n_shap": int(top_n_shap),
        },
        "config_fingerprint": config_fingerprint(Path(config_path).parent),
        "code_provenance": git_provenance(),
        "outputs": {
            "summary_path": str(summary_path),
            "annual_manifest_path": str(manifest_path),
        },
        "steps": [],
    }
    _write_json(manifest_path, manifest)

    try:
        pipeline_result = run_pipeline_step(root=root, modeling_output=modeling_output)
        manifest["steps"].append(
            {
                "step_name": "pipeline",
                "status": "completed",
                **pipeline_result,
            }
        )

        tuning_result = None
        promotion_result = None
        if mode == "tune":
            tuning_result = run_tuning_step(
                input_path=modeling_output,
                feature_set_name=feature_set_name,
                search_output_root=search_output_root,
                iterations=iterations,
                random_state=random_state,
                min_precision=min_precision,
                threshold_min=threshold_min,
                threshold_max=threshold_max,
                threshold_step=threshold_step,
                time_column=time_column,
                validation_year=validation_year,
                test_year=test_year,
            )
            manifest["steps"].append(
                {
                    "step_name": "tuning",
                    "status": "completed",
                    "search_dir": tuning_result["search_dir"],
                    "summary_path": tuning_result["summary_path"],
                    "best_candidate": tuning_result["best_candidate"],
                }
            )

            if promote_best:
                promotion_result = promote_tuning_result_step(
                    search_dir=Path(tuning_result["search_dir"]),
                    config_path=config_path,
                    promotion_output_root=promotion_output_root,
                )
                manifest["steps"].append(
                    {
                        "step_name": "promotion",
                        "status": "completed",
                        **promotion_result,
                    }
                )

        if mode == "tune" and tuning_result is not None and not promote_best:
            best_candidate = tuning_result["best_candidate"]
            training_result = train_model_step(
                input_path=modeling_output,
                feature_set_name=feature_set_name,
                model_output_root=model_output_root,
                config_path=config_path,
                random_state=random_state,
                threshold=float(best_candidate["selected_threshold"]),
                xgb_params=dict(best_candidate["params"]),
                write_shap=write_shap,
                top_n_shap=top_n_shap,
                time_column=time_column,
                validation_year=validation_year,
                test_year=test_year,
            )
        else:
            training_result = train_model_step(
                input_path=modeling_output,
                feature_set_name=feature_set_name,
                model_output_root=model_output_root,
                config_path=config_path,
                random_state=random_state,
                write_shap=write_shap,
                top_n_shap=top_n_shap,
                time_column=time_column,
                validation_year=validation_year,
                test_year=test_year,
            )
        manifest["steps"].append(
            {
                "step_name": "training",
                "status": "completed",
                **training_result,
            }
        )

        summary = {
            "run_directory": str(run_dir),
            "mode": mode,
            "promote_best": bool(promote_best),
            "pipeline_result": pipeline_result,
            "tuning_result": tuning_result,
            "promotion_result": promotion_result,
            "training_result": training_result,
            "summary_path": str(summary_path),
            "annual_manifest_path": str(manifest_path),
        }
        _write_json(summary_path, summary)

        manifest["status"] = "completed"
        manifest["completed_at_utc"] = _utc_now_iso()
        _write_json(manifest_path, manifest)
        return summary
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["completed_at_utc"] = _utc_now_iso()
        manifest["error"] = str(exc)
        _write_json(manifest_path, manifest)
        raise
