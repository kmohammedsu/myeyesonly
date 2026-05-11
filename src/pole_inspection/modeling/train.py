from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.pole_inspection.utils.policy_helpers import (
    config_fingerprint,
    git_provenance,
    load_policies,
)


DEFAULT_INPUT = Path("data/processed/7_modeling.csv")
DEFAULT_OUTPUT_ROOT = Path("artifacts/modeling_runs")
FEATURE_GROUPS = ("numeric", "ordinal", "binary", "count", "categorical")
DEFAULT_TIME_COLUMN = "year"
RUN_MANIFEST_FILE = "run_manifest.json"


def load_model_training_defaults() -> dict:
    """Load promoted training defaults from shared config."""
    return load_policies()["model_training_defaults"]


MODEL_TRAINING_DEFAULTS = load_model_training_defaults()
DEFAULT_XGB_PARAMS = dict(MODEL_TRAINING_DEFAULTS["xgboost_params"])
DEFAULT_THRESHOLD = float(MODEL_TRAINING_DEFAULTS["threshold"])


def load_feature_schema() -> dict:
    """Load the modeling feature schema from the shared policy config."""
    return load_policies()["modeling_feature_schema"]


def _utc_now_iso() -> str:
    """Return the current UTC time in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def _unique(values: list[str]) -> list[str]:
    """Return values in original order while removing duplicates."""
    seen: set[str] = set()
    out: list[str] = []
    for value in values:
        if value not in seen:
            out.append(value)
            seen.add(value)
    return out


def _empty_feature_groups() -> dict[str, list[str]]:
    """Create an empty feature-group structure for a new feature set."""
    return {group_name: [] for group_name in FEATURE_GROUPS}


def _drop_features(groups: dict[str, list[str]], drop_columns: list[str]) -> dict[str, list[str]]:
    """Remove excluded columns from every feature group."""
    drop_set = set(drop_columns)
    return {
        group_name: [column for column in columns if column not in drop_set]
        for group_name, columns in groups.items()
    }


def _validate_feature_groups(groups: dict[str, list[str]]) -> None:
    """Ensure each selected feature belongs to only one modeling type."""
    seen: dict[str, str] = {}
    duplicates: list[str] = []
    for group_name, columns in groups.items():
        for column in columns:
            if column in seen:
                duplicates.append(f"{column} ({seen[column]}, {group_name})")
            else:
                seen[column] = group_name
    if duplicates:
        raise ValueError("Feature columns can only appear in one group: " + "; ".join(duplicates))


def resolve_feature_set(
    schema: dict | None = None,
    feature_set_name: str | None = None,
) -> dict:
    """Resolve the active/named feature set into selected columns and groups."""
    schema = schema or load_feature_schema()
    feature_sets = schema["feature_sets"]
    selected_name = feature_set_name or schema["active_feature_set"]
    resolving: set[str] = set()

    def resolve_one(name: str) -> dict[str, list[str]]:
        """Resolve one feature set, including inherited parent feature sets."""
        if name not in feature_sets:
            raise KeyError(f"Unknown modeling feature set: {name}")
        if name in resolving:
            raise ValueError(f"Circular modeling feature-set inheritance at: {name}")

        resolving.add(name)
        raw_feature_set = feature_sets[name]
        parent_name = raw_feature_set.get("inherits")
        groups = resolve_one(parent_name) if parent_name else _empty_feature_groups()

        # Start with parent/base groups, then layer this feature set's direct columns on top.
        for group_name in FEATURE_GROUPS:
            groups[group_name] = _unique(groups[group_name] + raw_feature_set.get(group_name, []))

        # "add" lets a derived feature set include a few extra columns without restating the base.
        for group_name, columns in raw_feature_set.get("add", {}).items():
            if group_name not in groups:
                raise KeyError(f"Unknown modeling feature group: {group_name}")
            groups[group_name] = _unique(groups[group_name] + columns)

        groups = _drop_features(groups, raw_feature_set.get("drop", []))
        resolving.remove(name)
        return groups

    feature_groups = resolve_one(selected_name)
    # Target, IDs, and always_exclude columns can stay in the CSV but never become model inputs.
    excluded_columns = [
        schema["target"],
        *schema.get("id_columns", []),
        *schema.get("always_exclude", []),
    ]
    feature_groups = _drop_features(feature_groups, excluded_columns)
    _validate_feature_groups(feature_groups)
    selected_features = _unique(
        [
            column
            for group_name in FEATURE_GROUPS
            for column in feature_groups[group_name]
        ]
    )

    return {
        "feature_set_name": selected_name,
        "target": schema["target"],
        "id_columns": schema.get("id_columns", []),
        "always_exclude": schema.get("always_exclude", []),
        "feature_groups": feature_groups,
        "selected_features": selected_features,
    }


def missing_modeling_columns(df: pd.DataFrame, feature_spec: dict) -> list[str]:
    """List required modeling columns that are absent from the input dataframe."""
    required_columns = [feature_spec["target"], *feature_spec["selected_features"]]
    return [column for column in required_columns if column not in df.columns]


def select_modeling_xy(
    df: pd.DataFrame,
    feature_set_name: str | None = None,
    schema: dict | None = None,
) -> tuple[pd.DataFrame, pd.Series, dict]:
    """Select raw feature columns and target from a model-ready dataframe."""
    feature_spec = resolve_feature_set(schema=schema, feature_set_name=feature_set_name)
    missing = missing_modeling_columns(df, feature_spec)
    if missing:
        raise KeyError("Modeling dataset missing selected columns: " + ", ".join(missing))

    X = df[feature_spec["selected_features"]].copy()
    y = df[feature_spec["target"]].copy()
    return X, y, feature_spec


def _json_safe(value):
    """Convert common non-JSON-native values before writing artifact JSON."""
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item"):
        try:
            return value.item()
        except ValueError:
            return str(value)
    return value


def _write_json(path: Path, payload: dict) -> None:
    """Write a JSON artifact with project-standard formatting."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=_json_safe)


def _make_run_dir(output_root: Path) -> Path:
    """Create a timestamped modeling artifact directory."""
    output_root.mkdir(parents=True, exist_ok=True)
    run_name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = output_root / run_name
    counter = 1
    while run_dir.exists():
        run_dir = output_root / f"{run_name}_{counter}"
        counter += 1
    run_dir.mkdir()
    return run_dir


def _manifest_outputs(run_dir: Path) -> dict[str, str]:
    """Return the standard artifact paths for one modeling run."""
    return {
        "metrics_path": str(run_dir / "metrics.json"),
        "feature_spec_path": str(run_dir / "feature_spec.json"),
        "predictions_path": str(run_dir / "predictions.csv"),
        "model_path": str(run_dir / "xgboost_model.json"),
        "run_manifest_path": str(run_dir / RUN_MANIFEST_FILE),
        "rejected_drivers_path": str(run_dir / "rejected_pole_shap_top_drivers.csv"),
        "rejected_importance_path": str(run_dir / "rejected_shap_feature_importance.csv"),
        "protective_drivers_path": str(run_dir / "rejected_pole_shap_protective_factors.csv"),
        "protective_importance_path": str(run_dir / "rejected_shap_protective_feature_importance.csv"),
    }


def _write_model_run_manifest(run_dir: Path, manifest: dict) -> None:
    """Persist the modeling run manifest to the run directory."""
    _write_json(run_dir / RUN_MANIFEST_FILE, manifest)


def _update_model_run_manifest(run_dir: Path, updates: dict) -> None:
    """Apply a small update to an existing run manifest if present."""
    path = run_dir / RUN_MANIFEST_FILE
    if not path.exists():
        return
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest.update(updates)
    _write_model_run_manifest(run_dir, manifest)


def _normalize_pole_class(value) -> str | None:
    """Normalize pole class values so policy mapping handles strings and numbers."""
    if pd.isna(value):
        return None
    text = str(value).strip()
    if text == "":
        return None
    try:
        numeric = float(text)
        if numeric.is_integer():
            return str(int(numeric))
    except ValueError:
        pass
    return text.upper()


def _encode_pole_class(series: pd.Series) -> pd.Series:
    """Encode pole class as ordered load values while preserving numeric fallbacks."""
    pole_class_to_load = load_policies()["feature_engineering"]["pole_class_to_load"]
    normalized = series.map(_normalize_pole_class)
    encoded = normalized.map(pole_class_to_load)
    fallback = pd.to_numeric(normalized, errors="coerce")
    return encoded.fillna(fallback).astype("float64")


def prepare_model_matrix(X: pd.DataFrame, feature_spec: dict) -> pd.DataFrame:
    """Convert selected raw features into numeric columns XGBoost can consume."""
    feature_groups = feature_spec["feature_groups"]
    categorical_columns = [
        column for column in feature_groups.get("categorical", []) if column in X.columns
    ]
    numeric_columns = [
        column
        for column in feature_spec["selected_features"]
        if column not in set(categorical_columns)
    ]

    working = X.copy()
    # Pole class is ordinal: H6/H5/etc. should keep strength order instead of one-hot encoding.
    if "pole_class" in working.columns and "pole_class" in feature_groups.get("ordinal", []):
        working["pole_class"] = _encode_pole_class(working["pole_class"])

    # XGBoost can handle missing numeric values, so failed coercions intentionally become NaN.
    numeric_frame = working[numeric_columns].apply(pd.to_numeric, errors="coerce")
    numeric_frame = numeric_frame.astype("float64")

    if not categorical_columns:
        return numeric_frame

    # Categorical columns become one-hot columns; train/test alignment happens after this step.
    categorical_frame = pd.get_dummies(
        working[categorical_columns].astype("string").fillna("__missing__"),
        columns=categorical_columns,
        dtype="int64",
    )
    return pd.concat([numeric_frame, categorical_frame], axis=1)


def _metadata_columns(df: pd.DataFrame, feature_spec: dict) -> list[str]:
    """Choose non-feature columns to carry into prediction and SHAP outputs."""
    candidates = [*feature_spec.get("id_columns", []), "pole", DEFAULT_TIME_COLUMN]
    return _unique([column for column in candidates if column in df.columns])


def _fit_xgboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    params: dict | None = None,
):
    """Fit the baseline XGBoost classifier with default and CLI-provided params."""
    from xgboost import XGBClassifier

    model_params = {**DEFAULT_XGB_PARAMS, **(params or {})}
    # Balance class weights from the training split unless the user explicitly overrides it.
    if model_params.get("scale_pos_weight") is None:
        positives = int(y_train.sum())
        negatives = int(len(y_train) - positives)
        model_params["scale_pos_weight"] = negatives / positives if positives else 1.0
    model = XGBClassifier(**model_params)
    model.fit(X_train, y_train)
    return model, model_params


def _classification_metrics(
    y_true: pd.Series,
    probabilities: np.ndarray,
    threshold: float,
) -> dict:
    """Compute classification metrics for one split at the chosen probability threshold."""
    from sklearn.metrics import (
        average_precision_score,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    predictions = (probabilities >= threshold).astype(int)
    labels = [0, 1]
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=labels).ravel()
    metrics = {
        "row_count": int(len(y_true)),
        "reject_count": int(y_true.sum()),
        "reject_rate": float(y_true.mean()),
        "threshold": float(threshold),
        "average_precision": float(average_precision_score(y_true, probabilities)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }
    # ROC AUC requires both classes; tiny/custom splits may not always have that.
    if y_true.nunique() == 2:
        metrics["roc_auc"] = float(roc_auc_score(y_true, probabilities))
    return metrics


def make_time_split(
    df: pd.DataFrame,
    time_column: str = DEFAULT_TIME_COLUMN,
    validation_year: int | None = None,
    test_year: int | None = None,
) -> tuple[pd.Series, dict]:
    """Create train/validation/test labels using chronological year boundaries."""
    if time_column not in df.columns:
        raise KeyError(f"Modeling dataset missing time split column: {time_column}")

    years = pd.to_numeric(df[time_column], errors="coerce")
    if years.isna().any():
        raise ValueError(f"Time split column contains missing or non-numeric values: {time_column}")

    available_years = sorted(int(year) for year in years.unique())
    if len(available_years) < 3 and (validation_year is None or test_year is None):
        raise ValueError("Automatic time split requires at least three distinct years.")

    # Default behavior rolls forward as new annual data arrives: newest=test, previous=validation.
    inferred_test_year = available_years[-1]
    test_year = int(test_year if test_year is not None else inferred_test_year)

    earlier_years = [year for year in available_years if year < test_year]
    if validation_year is None:
        if not earlier_years:
            raise ValueError("Automatic time split could not find a validation year before test year.")
        validation_year = earlier_years[-1]
    validation_year = int(validation_year)

    if validation_year >= test_year:
        raise ValueError("validation_year must be earlier than test_year.")

    # Years are treated as boundaries, so future data after test_year stays in the test holdout.
    split_labels = pd.Series("train", index=df.index, dtype="object")
    split_labels.loc[years >= validation_year] = "validation"
    split_labels.loc[years >= test_year] = "test"

    split_counts = split_labels.value_counts().to_dict()
    missing_splits = [name for name in ["train", "validation", "test"] if split_counts.get(name, 0) == 0]
    if missing_splits:
        raise ValueError("Time split produced empty split(s): " + ", ".join(missing_splits))

    split_info = {
        "strategy": "time",
        "time_column": time_column,
        "validation_year": validation_year,
        "test_year": test_year,
        "available_years": available_years,
        "row_counts": {name: int(split_counts.get(name, 0)) for name in ["train", "validation", "test"]},
    }
    return split_labels, split_info


def _prepare_model_matrix_for_split(
    X_raw: pd.DataFrame,
    feature_spec: dict,
    split_labels: pd.Series,
) -> pd.DataFrame:
    """Prepare model columns while preventing future-only categories from entering training."""
    # Build train columns first so validation/test-only categories do not become train features.
    train_matrix = prepare_model_matrix(X_raw.loc[split_labels.eq("train")], feature_spec)
    all_matrix = prepare_model_matrix(X_raw, feature_spec)
    # Reindex all rows to the train feature columns; unseen future categories become all-zero.
    return all_matrix.reindex(columns=train_matrix.columns, fill_value=0)


def _build_predictions_frame(
    df: pd.DataFrame,
    feature_spec: dict,
    y: pd.Series,
    probabilities: pd.Series,
    split_labels: pd.Series,
) -> pd.DataFrame:
    """Build the row-level prediction artifact with metadata and split labels."""
    metadata_columns = _metadata_columns(df, feature_spec)
    out = df.loc[y.index, metadata_columns].copy() if metadata_columns else pd.DataFrame(index=y.index)
    out.insert(0, "row_index", y.index)
    out["split"] = split_labels.loc[y.index].values
    out["actual_reject"] = y.astype(int).values
    out["predicted_reject_probability"] = probabilities.loc[y.index].values
    return out


def _rank_positive_shap_indices(row_values: np.ndarray, top_n: int) -> list[int]:
    """Return feature indices that most increase rejection probability for one row."""
    positive_order = [idx for idx in np.argsort(row_values)[::-1] if row_values[idx] > 0]
    if len(positive_order) < top_n:
        # If there are not enough positive drivers, fill remaining slots by absolute impact.
        positive_order.extend(
            idx for idx in np.argsort(np.abs(row_values))[::-1] if idx not in positive_order
        )
    return positive_order[:top_n]


def _rank_negative_shap_indices(row_values: np.ndarray, top_n: int) -> list[int]:
    """Return feature indices that most decrease rejection probability for one row."""
    negative_order = [idx for idx in np.argsort(row_values) if row_values[idx] < 0]
    return negative_order[:top_n]


def _build_shap_driver_records(
    X_model: pd.DataFrame,
    predictions: pd.Series,
    metadata: pd.DataFrame,
    shap_values: np.ndarray,
    top_n: int,
    index_selector,
) -> pd.DataFrame:
    """Build a per-row SHAP export using the selected feature ordering."""
    feature_names = list(X_model.columns)
    records: list[dict] = []
    for row_position, row_index in enumerate(X_model.index):
        row_values = shap_values[row_position]
        top_indices = index_selector(row_values, top_n)

        record = metadata.loc[row_index].to_dict() if row_index in metadata.index else {}
        record["row_index"] = int(row_index)
        record["predicted_reject_probability"] = float(predictions.loc[row_index])
        for rank, feature_index in enumerate(top_indices, start=1):
            feature_name = feature_names[feature_index]
            record[f"feature_{rank}"] = feature_name
            record[f"feature_{rank}_value"] = _json_safe(X_model.loc[row_index, feature_name])
            record[f"feature_{rank}_shap"] = float(row_values[feature_index])
        records.append(record)
    return pd.DataFrame(records)


def _compute_rejected_shap_drivers(
    model,
    X_model: pd.DataFrame,
    predictions: pd.Series,
    metadata: pd.DataFrame,
    top_n: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute rejected-pole SHAP exports for reject-driving and protective factors."""
    import shap

    explainer = shap.TreeExplainer(model)
    raw_values = explainer.shap_values(X_model)
    # Some SHAP versions return one array per class; for binary reject modeling use class 1.
    shap_values = raw_values[-1] if isinstance(raw_values, list) else raw_values
    shap_values = np.asarray(shap_values)

    feature_names = list(X_model.columns)
    rejected_drivers = _build_shap_driver_records(
        X_model,
        predictions,
        metadata,
        shap_values,
        top_n,
        index_selector=_rank_positive_shap_indices,
    )
    protective_drivers = _build_shap_driver_records(
        X_model,
        predictions,
        metadata,
        shap_values,
        top_n,
        index_selector=_rank_negative_shap_indices,
    )

    # This second output is the global SHAP ranking across the rejected-pole subset.
    shap_importance = pd.DataFrame(
        {
            "feature": feature_names,
            "mean_abs_shap_rejected": np.abs(shap_values).mean(axis=0),
            "mean_shap_rejected": shap_values.mean(axis=0),
        }
    ).sort_values("mean_abs_shap_rejected", ascending=False)
    negative_shap_values = np.minimum(shap_values, 0.0)
    protective_importance = pd.DataFrame(
        {
            "feature": feature_names,
            "mean_abs_negative_shap_rejected": np.abs(negative_shap_values).mean(axis=0),
            "mean_negative_shap_rejected": negative_shap_values.mean(axis=0),
        }
    ).sort_values("mean_abs_negative_shap_rejected", ascending=False)
    return rejected_drivers, shap_importance, protective_drivers, protective_importance


def run_baseline_model(
    input_path: Path = DEFAULT_INPUT,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    feature_set_name: str | None = None,
    random_state: int = 42,
    threshold: float = DEFAULT_THRESHOLD,
    xgb_params: dict | None = None,
    write_shap: bool = True,
    top_n_shap: int = 10,
    time_column: str = DEFAULT_TIME_COLUMN,
    validation_year: int | None = None,
    test_year: int | None = None,
) -> Path:
    """Train the baseline model and write metrics, predictions, model, and SHAP artifacts."""
    started_at = _utc_now_iso()
    provenance = {
        "config_fingerprint": config_fingerprint(),
        "code_provenance": git_provenance(),
    }
    run_dir: Path | None = None
    manifest: dict | None = None

    def _persist_failure_manifest(error: Exception) -> None:
        if run_dir is None or manifest is None:
            return
        failed = {
            **manifest,
            "status": "failed",
            "completed_at_utc": _utc_now_iso(),
            "error": str(error),
        }
        _write_model_run_manifest(run_dir, failed)

    df = pd.read_csv(input_path, low_memory=False)
    X_raw, y_raw, feature_spec = select_modeling_xy(df, feature_set_name=feature_set_name)
    y = pd.to_numeric(y_raw, errors="raise").astype(int)
    if y.nunique() != 2:
        raise ValueError("Modeling target must contain both reject and non-reject rows.")

    # Split before model prep so dummy columns are based only on categories seen in training.
    split_labels, split_info = make_time_split(
        df,
        time_column=time_column,
        validation_year=validation_year,
        test_year=test_year,
    )
    X_model = _prepare_model_matrix_for_split(X_raw, feature_spec, split_labels)

    # Fit only on historical training years; validation/test stay untouched for evaluation.
    train_index = split_labels.eq("train")
    validation_index = split_labels.eq("validation")
    test_index = split_labels.eq("test")
    X_train = X_model.loc[train_index]
    y_train = y.loc[train_index]
    if y_train.nunique() != 2:
        raise ValueError("Training split must contain both reject and non-reject rows.")

    run_dir = _make_run_dir(output_root)
    manifest = {
        "run_directory": str(run_dir),
        "started_at_utc": started_at,
        "status": "running",
        "input_path": str(input_path),
        "feature_set_name": feature_spec["feature_set_name"],
        "random_state": int(random_state),
        "threshold": float(threshold),
        "time_column": time_column,
        "validation_year": validation_year,
        "test_year": test_year,
        "write_shap": bool(write_shap),
        "top_n_shap": int(top_n_shap),
        **provenance,
        "outputs": _manifest_outputs(run_dir),
    }
    _write_model_run_manifest(run_dir, manifest)

    try:
        model, model_params = _fit_xgboost(X_train, y_train, params=xgb_params)
        # Score every row so predictions, SHAP, and split-level metrics use one consistent model output.
        all_probabilities = pd.Series(
            model.predict_proba(X_model)[:, 1],
            index=X_model.index,
            name="predicted_reject_probability",
        )

        # Save the resolved model features so every run is reproducible after config changes.
        feature_spec_with_model = {
            **feature_spec,
            "prepared_feature_names": list(X_model.columns),
            "split": split_info,
        }
        metrics = {
            "input_path": str(input_path),
            "feature_set_name": feature_spec["feature_set_name"],
            "model": "xgboost",
            "split": split_info,
            "random_state": int(random_state),
            "threshold": float(threshold),
            "xgb_params": model_params,
            **provenance,
            "train": _classification_metrics(
                y_train,
                all_probabilities.loc[train_index].to_numpy(),
                threshold,
            ),
            "validation": _classification_metrics(
                y.loc[validation_index],
                all_probabilities.loc[validation_index].to_numpy(),
                threshold,
            ),
            "test": _classification_metrics(
                y.loc[test_index],
                all_probabilities.loc[test_index].to_numpy(),
                threshold,
            ),
        }

        metadata = df.loc[X_model.index, _metadata_columns(df, feature_spec)].copy()
        metadata["split"] = split_labels.loc[X_model.index].values
        predictions = _build_predictions_frame(
            df,
            feature_spec,
            y,
            all_probabilities,
            split_labels,
        )

        _write_json(run_dir / "metrics.json", metrics)
        _write_json(run_dir / "feature_spec.json", feature_spec_with_model)
        predictions.to_csv(run_dir / "predictions.csv", index=False)
        model.save_model(run_dir / "xgboost_model.json")

        if write_shap:
            # SHAP is calculated for actual rejected poles because the project goal is reject explanations.
            rejected_index = y[y == 1].index
            rejected_drivers, shap_importance, protective_drivers, protective_importance = _compute_rejected_shap_drivers(
                model,
                X_model.loc[rejected_index],
                all_probabilities,
                metadata,
                top_n=top_n_shap,
            )
            rejected_drivers.to_csv(run_dir / "rejected_pole_shap_top_drivers.csv", index=False)
            shap_importance.to_csv(run_dir / "rejected_shap_feature_importance.csv", index=False)
            protective_drivers.to_csv(run_dir / "rejected_pole_shap_protective_factors.csv", index=False)
            protective_importance.to_csv(run_dir / "rejected_shap_protective_feature_importance.csv", index=False)

        completed_manifest = {
            **manifest,
            "status": "completed",
            "completed_at_utc": _utc_now_iso(),
            "split": split_info,
            "xgb_params": model_params,
        }
        _write_model_run_manifest(run_dir, completed_manifest)
        return run_dir
    except Exception as exc:
        _persist_failure_manifest(exc)
        raise


def write_model_run_visualizations(run_dir: Path) -> list[Path]:
    """Generate plot artifacts for a completed modeling run."""
    from scripts.visualize_model_run import visualize_model_run

    plot_paths = visualize_model_run(run_dir)
    _update_model_run_manifest(
        run_dir,
        {
            "plot_paths": [str(path) for path in plot_paths],
            "plots_generated_at_utc": _utc_now_iso(),
        },
    )
    return plot_paths


def main() -> None:
    """Parse CLI options, validate selected columns, and run baseline modeling."""
    parser = argparse.ArgumentParser(
        description="Train a time-split XGBoost model and export SHAP drivers for rejected poles."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--feature-set", default=None)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--no-shap", action="store_true")
    parser.add_argument("--top-n-shap", type=int, default=10)
    parser.add_argument("--time-column", default=DEFAULT_TIME_COLUMN)
    parser.add_argument("--validation-year", type=int, default=None)
    parser.add_argument("--test-year", type=int, default=None)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--n-estimators", type=int, default=DEFAULT_XGB_PARAMS["n_estimators"])
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_XGB_PARAMS["learning_rate"])
    parser.add_argument("--max-depth", type=int, default=DEFAULT_XGB_PARAMS["max_depth"])
    parser.add_argument("--min-child-weight", type=float, default=DEFAULT_XGB_PARAMS["min_child_weight"])
    parser.add_argument("--subsample", type=float, default=DEFAULT_XGB_PARAMS["subsample"])
    parser.add_argument("--colsample-bytree", type=float, default=DEFAULT_XGB_PARAMS["colsample_bytree"])
    parser.add_argument("--reg-lambda", type=float, default=DEFAULT_XGB_PARAMS["reg_lambda"])
    parser.add_argument("--reg-alpha", type=float, default=DEFAULT_XGB_PARAMS["reg_alpha"])
    parser.add_argument("--scale-pos-weight", type=float, default=DEFAULT_XGB_PARAMS.get("scale_pos_weight"))
    args = parser.parse_args()

    # Fast preflight: check selected features and time column before the heavier training step.
    schema = load_feature_schema()
    feature_spec = resolve_feature_set(schema=schema, feature_set_name=args.feature_set)
    columns = pd.read_csv(args.input, nrows=0).columns
    missing = missing_modeling_columns(
        pd.DataFrame(columns=columns),
        feature_spec,
    )
    if missing:
        raise KeyError("Modeling dataset missing selected columns: " + ", ".join(missing))
    if args.time_column not in columns:
        raise KeyError(f"Modeling dataset missing time split column: {args.time_column}")

    print(
        f"{feature_spec['feature_set_name']}: "
        f"{len(feature_spec['selected_features'])} features available in {args.input}"
    )
    if args.validate_only:
        return

    xgb_params = {
        "n_estimators": args.n_estimators,
        "learning_rate": args.learning_rate,
        "max_depth": args.max_depth,
        "min_child_weight": args.min_child_weight,
        "subsample": args.subsample,
        "colsample_bytree": args.colsample_bytree,
        "reg_lambda": args.reg_lambda,
        "reg_alpha": args.reg_alpha,
        "random_state": args.random_state,
        "scale_pos_weight": args.scale_pos_weight,
    }
    run_dir = run_baseline_model(
        input_path=args.input,
        output_root=args.output_root,
        feature_set_name=args.feature_set,
        random_state=args.random_state,
        threshold=args.threshold,
        xgb_params=xgb_params,
        write_shap=not args.no_shap,
        top_n_shap=args.top_n_shap,
        time_column=args.time_column,
        validation_year=args.validation_year,
        test_year=args.test_year,
    )
    plot_paths = write_model_run_visualizations(run_dir)
    print(f"modeling artifacts written to {run_dir}")
    print("visualization artifacts written:")
    for path in plot_paths:
        print(f"- {path}")


if __name__ == "__main__":
    main()
