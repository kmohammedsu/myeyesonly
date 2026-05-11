from __future__ import annotations

from dataclasses import dataclass
import json
from math import prod
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import ParameterSampler

from src.pole_inspection.modeling import train as modeling
from src.pole_inspection.utils.policy_helpers import config_fingerprint, git_provenance


DEFAULT_INPUT = modeling.DEFAULT_INPUT
DEFAULT_MODEL_OUTPUT_ROOT = modeling.DEFAULT_OUTPUT_ROOT
DEFAULT_SEARCH_OUTPUT_ROOT = Path("artifacts/model_searches")
DEFAULT_SEARCH_ITERATIONS = 24
DEFAULT_THRESHOLD_MIN = 0.05
DEFAULT_THRESHOLD_MAX = 0.95
DEFAULT_THRESHOLD_STEP = 0.01
SEARCH_MANIFEST_FILE = "search_manifest.json"
SEARCH_PARAM_GRID = {
    "n_estimators": [200, 300, 500, 700, 900, 1200],
    "learning_rate": [0.02, 0.03, 0.05, 0.08, 0.12, 0.18],
    "max_depth": [2, 3, 4, 5, 6],
    "min_child_weight": [1.0, 3.0, 5.0, 7.0, 10.0],
    "subsample": [0.6, 0.75, 0.85, 0.95, 1.0],
    "colsample_bytree": [0.6, 0.75, 0.85, 0.95, 1.0],
    "reg_lambda": [0.1, 1.0, 3.0, 5.0, 10.0, 20.0],
    "reg_alpha": [0.0, 0.1, 0.5, 1.0, 3.0],
    "scale_pos_weight_multiplier": [0.5, 0.75, 1.0, 1.25, 1.5, 2.0],
}
SEARCH_PARAM_KEYS = (
    "n_estimators",
    "learning_rate",
    "max_depth",
    "min_child_weight",
    "subsample",
    "colsample_bytree",
    "reg_lambda",
    "reg_alpha",
    "scale_pos_weight_multiplier",
)
XGB_PARAM_KEYS = (
    "n_estimators",
    "learning_rate",
    "max_depth",
    "min_child_weight",
    "subsample",
    "colsample_bytree",
    "reg_lambda",
    "reg_alpha",
    "scale_pos_weight",
)
METRIC_KEYS = (
    "row_count",
    "reject_count",
    "reject_rate",
    "threshold",
    "average_precision",
    "precision",
    "recall",
    "f1",
    "true_negative",
    "false_positive",
    "false_negative",
    "true_positive",
    "roc_auc",
)


@dataclass
class SearchDataset:
    """Model-ready data and split metadata shared across hyperparameter candidates."""

    X_model: pd.DataFrame
    y: pd.Series
    split_labels: pd.Series
    feature_spec: dict
    split_info: dict
    auto_scale_pos_weight: float

    @property
    def train_index(self) -> pd.Series:
        return self.split_labels.eq("train")

    @property
    def validation_index(self) -> pd.Series:
        return self.split_labels.eq("validation")

    @property
    def test_index(self) -> pd.Series:
        return self.split_labels.eq("test")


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


def _default_candidate() -> dict:
    """Use the current training defaults as the first search candidate."""
    candidate = {
        "n_estimators": modeling.DEFAULT_XGB_PARAMS["n_estimators"],
        "learning_rate": modeling.DEFAULT_XGB_PARAMS["learning_rate"],
        "max_depth": modeling.DEFAULT_XGB_PARAMS["max_depth"],
        "min_child_weight": modeling.DEFAULT_XGB_PARAMS["min_child_weight"],
        "subsample": modeling.DEFAULT_XGB_PARAMS["subsample"],
        "colsample_bytree": modeling.DEFAULT_XGB_PARAMS["colsample_bytree"],
        "reg_lambda": modeling.DEFAULT_XGB_PARAMS["reg_lambda"],
        "reg_alpha": modeling.DEFAULT_XGB_PARAMS["reg_alpha"],
    }
    if modeling.DEFAULT_XGB_PARAMS.get("scale_pos_weight") is not None:
        candidate["scale_pos_weight"] = float(modeling.DEFAULT_XGB_PARAMS["scale_pos_weight"])
    else:
        candidate["scale_pos_weight_multiplier"] = 1.0
    return candidate


def _search_outputs(search_dir: Path) -> dict[str, str]:
    """Return the standard artifact paths for one model-search run."""
    return {
        "leaderboard_path": str(search_dir / "leaderboard.csv"),
        "best_params_path": str(search_dir / "best_params.json"),
        "best_threshold_path": str(search_dir / "best_threshold.json"),
        "summary_path": str(search_dir / "summary.json"),
        "search_manifest_path": str(search_dir / SEARCH_MANIFEST_FILE),
    }


def _write_search_manifest(search_dir: Path, manifest: dict) -> None:
    """Persist the model-search manifest to the search directory."""
    _write_json(search_dir / SEARCH_MANIFEST_FILE, manifest)


def load_search_dataset(
    input_path: Path = DEFAULT_INPUT,
    feature_set_name: str | None = None,
    time_column: str = modeling.DEFAULT_TIME_COLUMN,
    validation_year: int | None = None,
    test_year: int | None = None,
) -> SearchDataset:
    """Load the shared modeling dataset once so candidate evaluation reuses the same split."""
    df = pd.read_csv(input_path, low_memory=False)
    X_raw, y_raw, feature_spec = modeling.select_modeling_xy(df, feature_set_name=feature_set_name)
    y = pd.to_numeric(y_raw, errors="raise").astype(int)
    if y.nunique() != 2:
        raise ValueError("Modeling target must contain both reject and non-reject rows.")

    split_labels, split_info = modeling.make_time_split(
        df,
        time_column=time_column,
        validation_year=validation_year,
        test_year=test_year,
    )
    X_model = modeling._prepare_model_matrix_for_split(X_raw, feature_spec, split_labels)
    train_index = split_labels.eq("train")
    y_train = y.loc[train_index]
    if y_train.nunique() != 2:
        raise ValueError("Training split must contain both reject and non-reject rows.")

    positives = int(y_train.sum())
    negatives = int(len(y_train) - positives)
    auto_scale_pos_weight = negatives / positives if positives else 1.0
    return SearchDataset(
        X_model=X_model,
        y=y,
        split_labels=split_labels,
        feature_spec=feature_spec,
        split_info=split_info,
        auto_scale_pos_weight=float(auto_scale_pos_weight),
    )


def build_threshold_grid(
    min_threshold: float = DEFAULT_THRESHOLD_MIN,
    max_threshold: float = DEFAULT_THRESHOLD_MAX,
    step: float = DEFAULT_THRESHOLD_STEP,
) -> list[float]:
    """Create the probability threshold grid used for recall selection."""
    if not 0 < min_threshold < 1:
        raise ValueError("min_threshold must be between 0 and 1.")
    if not 0 < max_threshold < 1:
        raise ValueError("max_threshold must be between 0 and 1.")
    if min_threshold > max_threshold:
        raise ValueError("min_threshold must be less than or equal to max_threshold.")
    if step <= 0:
        raise ValueError("step must be positive.")

    raw = np.arange(min_threshold, max_threshold + (step / 2), step)
    thresholds = [round(float(value), 10) for value in raw if min_threshold <= value <= max_threshold]
    if not thresholds:
        raise ValueError("Threshold grid is empty.")
    return thresholds


def build_search_candidates(
    iterations: int = DEFAULT_SEARCH_ITERATIONS,
    random_state: int = 42,
) -> list[dict]:
    """Build a default-first random search candidate list for XGBoost."""
    if iterations < 1:
        raise ValueError("iterations must be at least 1.")

    default_candidate = _default_candidate()
    if iterations == 1:
        return [default_candidate]

    total_grid_size = prod(len(values) for values in SEARCH_PARAM_GRID.values())
    sample_count = min(iterations - 1, total_grid_size)
    sampled = list(ParameterSampler(SEARCH_PARAM_GRID, n_iter=sample_count, random_state=random_state))

    seen = {tuple(sorted(default_candidate.items()))}
    candidates = [default_candidate]
    for candidate in sampled:
        key = tuple(sorted(candidate.items()))
        if key in seen:
            continue
        candidates.append(candidate)
        seen.add(key)
        if len(candidates) >= iterations:
            break
    return candidates


def resolve_candidate_params(
    candidate: dict,
    auto_scale_pos_weight: float,
    random_state: int,
) -> dict:
    """Translate search-space fields into concrete XGBoost parameters."""
    params = {
        key: candidate[key]
        for key in SEARCH_PARAM_KEYS
        if key in candidate and key != "scale_pos_weight_multiplier"
    }
    if "scale_pos_weight" in candidate:
        params["scale_pos_weight"] = float(candidate["scale_pos_weight"])
    else:
        multiplier = float(candidate.get("scale_pos_weight_multiplier", 1.0))
        params["scale_pos_weight"] = float(auto_scale_pos_weight * multiplier)
    params["random_state"] = int(random_state)
    return params


def select_recall_threshold(
    y_true: pd.Series,
    probabilities: np.ndarray | pd.Series,
    thresholds: list[float],
    min_precision: float | None = None,
) -> dict:
    """Choose the threshold with the highest recall on the validation split."""
    y_series = pd.Series(y_true).reset_index(drop=True)
    probabilities_array = np.asarray(probabilities, dtype="float64")
    if len(y_series) != len(probabilities_array):
        raise ValueError("y_true and probabilities must have the same length.")
    if y_series.nunique() != 2:
        raise ValueError("Threshold selection requires both reject and non-reject rows.")
    if min_precision is not None and not 0 <= min_precision <= 1:
        raise ValueError("min_precision must be between 0 and 1.")

    rows = []
    for threshold in thresholds:
        metrics = modeling._classification_metrics(y_series, probabilities_array, float(threshold))
        constraint_met = min_precision is None or metrics["precision"] >= min_precision
        rows.append(
            {
                **metrics,
                "threshold": float(threshold),
                "constraint_met": bool(constraint_met),
            }
        )

    results = pd.DataFrame(rows)
    eligible = results
    used_precision_fallback = False
    if min_precision is not None:
        eligible = results[results["constraint_met"]].copy()
        if eligible.empty:
            eligible = results
            used_precision_fallback = True

    best = eligible.sort_values(
        by=["recall", "precision", "average_precision", "threshold"],
        ascending=[False, False, False, False],
        kind="stable",
    ).iloc[0]
    selected = best.to_dict()
    selected["constraint_met"] = bool(selected["constraint_met"])
    selected["used_precision_fallback"] = used_precision_fallback
    if min_precision is not None:
        selected["min_precision"] = float(min_precision)
    return selected


def _prefix_metrics(prefix: str, metrics: dict) -> dict:
    return {f"{prefix}_{key}": value for key, value in metrics.items()}


def evaluate_search_candidate(
    candidate_id: int,
    candidate: dict,
    dataset: SearchDataset,
    thresholds: list[float],
    random_state: int,
    min_precision: float | None = None,
) -> dict:
    """Fit one candidate, choose its best validation threshold, and record validation/test metrics."""
    params = resolve_candidate_params(candidate, dataset.auto_scale_pos_weight, random_state)
    model, model_params = modeling._fit_xgboost(
        dataset.X_model.loc[dataset.train_index],
        dataset.y.loc[dataset.train_index],
        params=params,
    )
    validation_probabilities = model.predict_proba(dataset.X_model.loc[dataset.validation_index])[:, 1]
    test_probabilities = model.predict_proba(dataset.X_model.loc[dataset.test_index])[:, 1]

    selected_threshold = select_recall_threshold(
        dataset.y.loc[dataset.validation_index],
        validation_probabilities,
        thresholds,
        min_precision=min_precision,
    )
    threshold = float(selected_threshold["threshold"])
    validation_metrics = {
        key: selected_threshold[key]
        for key in METRIC_KEYS
        if key in selected_threshold
    }
    test_metrics = modeling._classification_metrics(
        dataset.y.loc[dataset.test_index],
        test_probabilities,
        threshold,
    )

    row = {
        "candidate_id": int(candidate_id),
        "status": "ok",
        "feature_set_name": dataset.feature_spec["feature_set_name"],
        "selected_threshold": threshold,
        "precision_constraint_met": bool(selected_threshold["constraint_met"]),
        "used_precision_fallback": bool(selected_threshold["used_precision_fallback"]),
        "auto_scale_pos_weight": float(dataset.auto_scale_pos_weight),
        "scale_pos_weight": float(model_params["scale_pos_weight"]),
    }
    row["scale_pos_weight_multiplier"] = float(
        candidate.get(
            "scale_pos_weight_multiplier",
            row["scale_pos_weight"] / float(dataset.auto_scale_pos_weight),
        )
    )
    for key in XGB_PARAM_KEYS:
        if key in model_params:
            row[key] = model_params[key]
    row.update(_prefix_metrics("validation", validation_metrics))
    row.update(_prefix_metrics("test", test_metrics))
    return row


def rank_search_results(results: pd.DataFrame) -> pd.DataFrame:
    """Rank successful candidates by validation recall with precision-aware tie-breakers."""
    if results.empty:
        return results.copy()
    return results.sort_values(
        by=[
            "precision_constraint_met",
            "validation_recall",
            "validation_precision",
            "validation_average_precision",
            "selected_threshold",
        ],
        ascending=[False, False, False, False, False],
        kind="stable",
    ).reset_index(drop=True)


def _candidate_summary(row: pd.Series) -> dict:
    summary = {
        "candidate_id": int(row["candidate_id"]),
        "feature_set_name": row["feature_set_name"],
        "selected_threshold": float(row["selected_threshold"]),
        "precision_constraint_met": bool(row["precision_constraint_met"]),
        "used_precision_fallback": bool(row["used_precision_fallback"]),
        "params": {key: _json_safe(row[key]) for key in XGB_PARAM_KEYS if key in row},
        "validation": {
            key.removeprefix("validation_"): _json_safe(row[key])
            for key in row.index
            if key.startswith("validation_")
        },
        "test": {
            key.removeprefix("test_"): _json_safe(row[key])
            for key in row.index
            if key.startswith("test_")
        },
    }
    return summary


def run_recall_search(
    input_path: Path = DEFAULT_INPUT,
    search_output_root: Path = DEFAULT_SEARCH_OUTPUT_ROOT,
    model_output_root: Path = DEFAULT_MODEL_OUTPUT_ROOT,
    feature_set_name: str | None = None,
    iterations: int = DEFAULT_SEARCH_ITERATIONS,
    random_state: int = 42,
    min_precision: float | None = None,
    threshold_min: float = DEFAULT_THRESHOLD_MIN,
    threshold_max: float = DEFAULT_THRESHOLD_MAX,
    threshold_step: float = DEFAULT_THRESHOLD_STEP,
    time_column: str = modeling.DEFAULT_TIME_COLUMN,
    validation_year: int | None = None,
    test_year: int | None = None,
    train_best_model: bool = True,
    write_shap: bool = True,
    top_n_shap: int = 10,
) -> dict:
    """Run a recall-first random search and optionally train the best full artifact run."""
    search_dir = modeling._make_run_dir(search_output_root)
    started_at = modeling._utc_now_iso()
    provenance = {
        "config_fingerprint": config_fingerprint(),
        "code_provenance": git_provenance(),
    }
    manifest = {
        "search_directory": str(search_dir),
        "started_at_utc": started_at,
        "status": "running",
        "input_path": str(input_path),
        "requested_feature_set_name": feature_set_name,
        "iterations_requested": int(iterations),
        "random_state": int(random_state),
        "threshold_grid": {
            "min": float(threshold_min),
            "max": float(threshold_max),
            "step": float(threshold_step),
        },
        "min_precision": _json_safe(min_precision),
        "time_column": time_column,
        "validation_year": validation_year,
        "test_year": test_year,
        "train_best_model": bool(train_best_model),
        "write_shap": bool(write_shap),
        "top_n_shap": int(top_n_shap),
        **provenance,
        "outputs": _search_outputs(search_dir),
    }
    _write_search_manifest(search_dir, manifest)

    try:
        dataset = load_search_dataset(
            input_path=input_path,
            feature_set_name=feature_set_name,
            time_column=time_column,
            validation_year=validation_year,
            test_year=test_year,
        )
        thresholds = build_threshold_grid(
            min_threshold=threshold_min,
            max_threshold=threshold_max,
            step=threshold_step,
        )
        candidates = build_search_candidates(iterations=iterations, random_state=random_state)
        rows = []
        for candidate_id, candidate in enumerate(candidates, start=1):
            try:
                rows.append(
                    evaluate_search_candidate(
                        candidate_id,
                        candidate,
                        dataset,
                        thresholds=thresholds,
                        random_state=random_state,
                        min_precision=min_precision,
                    )
                )
            except Exception as exc:
                failed = {
                    "candidate_id": int(candidate_id),
                    "status": "failed",
                    "feature_set_name": dataset.feature_spec["feature_set_name"],
                    "error": str(exc),
                }
                for key in (*SEARCH_PARAM_KEYS, "scale_pos_weight"):
                    if key in candidate:
                        failed[key] = candidate[key]
                rows.append(failed)

        leaderboard = pd.DataFrame(rows)
        successful = leaderboard[leaderboard["status"].eq("ok")].copy()
        leaderboard_path = search_dir / "leaderboard.csv"
        if successful.empty:
            leaderboard.to_csv(leaderboard_path, index=False)
            raise RuntimeError(f"Hyperparameter search failed for all {len(candidates)} candidates.")

        ranked = rank_search_results(successful)
        failed = leaderboard[leaderboard["status"].ne("ok")].copy()
        leaderboard_out = pd.concat([ranked, failed], ignore_index=True)
        leaderboard_out.to_csv(leaderboard_path, index=False)

        best_row = ranked.iloc[0]
        best_summary = _candidate_summary(best_row)
        best_params_path = search_dir / "best_params.json"
        best_threshold_path = search_dir / "best_threshold.json"
        _write_json(best_params_path, best_summary["params"])
        _write_json(
            best_threshold_path,
            {
                "selected_threshold": best_summary["selected_threshold"],
                "precision_constraint_met": best_summary["precision_constraint_met"],
                "used_precision_fallback": best_summary["used_precision_fallback"],
                "min_precision": min_precision,
            },
        )

        summary = {
            "input_path": str(input_path),
            "search_dir": str(search_dir),
            "leaderboard_path": str(leaderboard_path),
            "feature_set_name": dataset.feature_spec["feature_set_name"],
            "iterations_requested": int(iterations),
            "candidates_evaluated": int(len(candidates)),
            "successful_candidates": int(len(ranked)),
            "failed_candidates": int(len(failed)),
            "threshold_grid": {
                "min": float(threshold_min),
                "max": float(threshold_max),
                "step": float(threshold_step),
                "count": int(len(thresholds)),
            },
            "min_precision": _json_safe(min_precision),
            "split": dataset.split_info,
            "best_candidate": best_summary,
            "best_params_path": str(best_params_path),
            "best_threshold_path": str(best_threshold_path),
            **provenance,
        }

        final_run_dir = None
        plot_paths: list[Path] = []
        if train_best_model:
            final_run_dir = modeling.run_baseline_model(
                input_path=input_path,
                output_root=model_output_root,
                feature_set_name=feature_set_name,
                random_state=random_state,
                threshold=best_summary["selected_threshold"],
                xgb_params=best_summary["params"],
                write_shap=write_shap,
                top_n_shap=top_n_shap,
                time_column=time_column,
                validation_year=validation_year,
                test_year=test_year,
            )
            plot_paths = modeling.write_model_run_visualizations(final_run_dir)
            summary["best_model_run_dir"] = str(final_run_dir)
            summary["best_model_plot_paths"] = [str(path) for path in plot_paths]

        summary_path = search_dir / "summary.json"
        _write_json(summary_path, summary)
        summary["summary_path"] = str(summary_path)
        if final_run_dir is not None:
            summary["best_model_run_dir"] = str(final_run_dir)
            summary["best_model_plot_paths"] = [str(path) for path in plot_paths]

        completed_manifest = {
            **manifest,
            "status": "completed",
            "completed_at_utc": modeling._utc_now_iso(),
            "feature_set_name": dataset.feature_spec["feature_set_name"],
            "split": dataset.split_info,
            "candidates_evaluated": int(len(candidates)),
            "successful_candidates": int(len(ranked)),
            "failed_candidates": int(len(failed)),
            "best_candidate": best_summary,
            "best_model_run_dir": str(final_run_dir) if final_run_dir is not None else None,
            "best_model_plot_paths": [str(path) for path in plot_paths],
        }
        _write_search_manifest(search_dir, completed_manifest)
        return summary
    except Exception as exc:
        failed_manifest = {
            **manifest,
            "status": "failed",
            "completed_at_utc": modeling._utc_now_iso(),
            "error": str(exc),
        }
        _write_search_manifest(search_dir, failed_manifest)
        raise
