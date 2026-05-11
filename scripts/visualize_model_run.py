from __future__ import annotations

import argparse
import json
from pathlib import Path
from textwrap import shorten

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve


DEFAULT_TOP_N = 15
PREDICTIONS_FILE = "predictions.csv"
METRICS_FILE = "metrics.json"
SHAP_IMPORTANCE_FILE = "rejected_shap_feature_importance.csv"
PROTECTIVE_SHAP_IMPORTANCE_FILE = "rejected_shap_protective_feature_importance.csv"
SHAP_DRIVERS_FILE = "rejected_pole_shap_top_drivers.csv"


def _load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path


def _test_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    if "split" not in predictions.columns:
        return predictions.copy()
    test_rows = predictions[predictions["split"].eq("test")].copy()
    return test_rows if not test_rows.empty else predictions.copy()


def _prediction_arrays(predictions: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    missing = [
        column
        for column in ["actual_reject", "predicted_reject_probability"]
        if column not in predictions.columns
    ]
    if missing:
        raise KeyError("predictions.csv missing required columns: " + ", ".join(missing))

    y_true = pd.to_numeric(predictions["actual_reject"], errors="raise").astype(int).to_numpy()
    probabilities = pd.to_numeric(
        predictions["predicted_reject_probability"],
        errors="raise",
    ).to_numpy()
    return y_true, probabilities


def plot_confusion_matrix(predictions: pd.DataFrame, threshold: float, output_dir: Path) -> Path:
    y_true, probabilities = _prediction_arrays(predictions)
    y_pred = (probabilities >= threshold).astype(int)
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])

    fig, ax = plt.subplots(figsize=(5.2, 4.5))
    image = ax.imshow(matrix, cmap="Blues")
    ax.figure.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks([0, 1], labels=["Keep", "Reject"])
    ax.set_yticks([0, 1], labels=["Keep", "Reject"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix (threshold={threshold:g})")

    max_value = matrix.max() if matrix.size else 0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            color = "white" if matrix[row, column] > max_value / 2 else "black"
            ax.text(column, row, f"{matrix[row, column]:,}", ha="center", va="center", color=color)

    return _save(fig, output_dir / "confusion_matrix.png")


def plot_precision_recall(predictions: pd.DataFrame, output_dir: Path) -> Path:
    y_true, probabilities = _prediction_arrays(predictions)
    precision, recall, _ = precision_recall_curve(y_true, probabilities)
    average_precision = average_precision_score(y_true, probabilities)
    baseline = float(np.mean(y_true))

    fig, ax = plt.subplots(figsize=(6.2, 4.5))
    ax.plot(recall, precision, linewidth=2.2, label=f"AP = {average_precision:.3f}")
    ax.axhline(baseline, color="0.55", linestyle="--", linewidth=1.2, label=f"Baseline = {baseline:.3f}")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve")
    ax.legend(loc="lower left")
    ax.grid(alpha=0.25)
    return _save(fig, output_dir / "precision_recall_curve.png")


def plot_score_distribution(predictions: pd.DataFrame, output_dir: Path) -> Path:
    y_true, probabilities = _prediction_arrays(predictions)
    bins = np.linspace(0, 1, 31)

    fig, ax = plt.subplots(figsize=(6.2, 4.5))
    for label, name, color in [(0, "Actual keep", "#4c78a8"), (1, "Actual reject", "#e45756")]:
        scores = probabilities[y_true == label]
        if len(scores):
            ax.hist(scores, bins=bins, alpha=0.65, label=name, color=color)
    ax.set_xlabel("Predicted reject probability")
    ax.set_ylabel("Pole count")
    ax.set_title("Prediction Score Distribution")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    return _save(fig, output_dir / "prediction_score_distribution.png")


def plot_calibration(predictions: pd.DataFrame, output_dir: Path) -> Path | None:
    y_true, probabilities = _prediction_arrays(predictions)
    if len(np.unique(y_true)) < 2:
        return None

    observed, predicted = calibration_curve(y_true, probabilities, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.plot([0, 1], [0, 1], color="0.55", linestyle="--", linewidth=1.2, label="Perfect calibration")
    ax.plot(predicted, observed, marker="o", linewidth=2, label="Model")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed reject rate")
    ax.set_title("Calibration Curve")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.25)
    return _save(fig, output_dir / "calibration_curve.png")


def _plot_ranked_feature_importance(
    path: Path,
    output_path: Path,
    top_n: int,
    value_column: str,
    xlabel: str,
    title: str,
    color: str,
) -> Path | None:
    if not path.exists():
        return None

    feature_importance = pd.read_csv(path)
    required = {"feature", value_column}
    if not required.issubset(feature_importance.columns):
        raise KeyError(f"{path.name} missing required columns: {sorted(required)}")

    top = feature_importance.nlargest(top_n, value_column).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, max(4.5, 0.35 * len(top))))
    ax.barh(top["feature"], top[value_column], color=color)
    ax.set_xlabel(xlabel)
    ax.set_title(f"Top {len(top)} {title}")
    ax.grid(axis="x", alpha=0.25)
    return _save(fig, output_path)


def plot_shap_importance(run_dir: Path, output_dir: Path, top_n: int) -> Path | None:
    return _plot_ranked_feature_importance(
        run_dir / SHAP_IMPORTANCE_FILE,
        output_dir / "rejected_shap_importance.png",
        top_n=top_n,
        value_column="mean_abs_shap_rejected",
        xlabel="Mean absolute SHAP value among rejected poles",
        title="Rejected-Pole SHAP Drivers",
        color="#72b7b2",
    )


def plot_protective_shap_importance(run_dir: Path, output_dir: Path, top_n: int) -> Path | None:
    return _plot_ranked_feature_importance(
        run_dir / PROTECTIVE_SHAP_IMPORTANCE_FILE,
        output_dir / "rejected_shap_protective_importance.png",
        top_n=top_n,
        value_column="mean_abs_negative_shap_rejected",
        xlabel="Mean absolute negative SHAP value among rejected poles",
        title="Protective Features for Rejected Poles",
        color="#4c78a8",
    )


def _format_driver_label(feature: object, value: object) -> str:
    label = str(feature)
    if pd.notna(value) and str(value) != "":
        label = f"{label} = {value}"
    return shorten(label, width=62, placeholder="...")


def _selected_driver_row(drivers: pd.DataFrame, row_index: int | None) -> pd.Series:
    if row_index is not None:
        matches = drivers[drivers["row_index"].eq(row_index)]
        if matches.empty:
            raise KeyError(f"No rejected SHAP driver row found for row_index={row_index}")
        return matches.iloc[0]
    return drivers.sort_values("predicted_reject_probability", ascending=False).iloc[0]


def plot_sample_rejected_pole_drivers(
    run_dir: Path,
    output_dir: Path,
    top_n: int,
    row_index: int | None = None,
) -> Path | None:
    path = run_dir / SHAP_DRIVERS_FILE
    if not path.exists():
        return None

    drivers = pd.read_csv(path)
    if drivers.empty:
        return None

    row = _selected_driver_row(drivers, row_index)
    records = []
    for rank in range(1, top_n + 1):
        feature_column = f"feature_{rank}"
        value_column = f"feature_{rank}_value"
        shap_column = f"feature_{rank}_shap"
        if feature_column not in row or shap_column not in row or pd.isna(row[feature_column]):
            break
        records.append(
            {
                "label": _format_driver_label(row[feature_column], row.get(value_column, "")),
                "shap": float(row[shap_column]),
            }
        )

    if not records:
        return None

    plot_df = pd.DataFrame(records).sort_values("shap")
    colors = np.where(plot_df["shap"] >= 0, "#e45756", "#4c78a8")
    title_bits = [f"Row {int(row['row_index'])}"]
    if "equipment" in row and pd.notna(row["equipment"]):
        title_bits.append(f"equipment {row['equipment']}")
    if "pole" in row and pd.notna(row["pole"]):
        title_bits.append(f"pole {row['pole']}")

    fig, ax = plt.subplots(figsize=(9, max(4.5, 0.4 * len(plot_df))))
    ax.barh(plot_df["label"], plot_df["shap"], color=colors)
    ax.axvline(0, color="0.35", linewidth=1)
    ax.set_xlabel("SHAP value")
    ax.set_title(
        "Top Drivers for Selected Rejected Pole\n"
        + " | ".join(title_bits)
        + f" | probability {float(row['predicted_reject_probability']):.3f}"
    )
    ax.grid(axis="x", alpha=0.25)
    return _save(fig, output_dir / "sample_rejected_pole_drivers.png")


def visualize_model_run(
    run_dir: Path,
    output_dir: Path | None = None,
    top_n: int = DEFAULT_TOP_N,
    row_index: int | None = None,
) -> list[Path]:
    run_dir = run_dir.resolve()
    output_dir = (output_dir or run_dir / "plots").resolve()
    metrics = _load_json(run_dir / METRICS_FILE)
    predictions = _test_predictions(pd.read_csv(run_dir / PREDICTIONS_FILE))
    threshold = float(metrics.get("test", {}).get("threshold", 0.5))

    plot_paths: list[Path] = [
        plot_confusion_matrix(predictions, threshold, output_dir),
        plot_precision_recall(predictions, output_dir),
        plot_score_distribution(predictions, output_dir),
    ]
    optional_paths = [
        plot_calibration(predictions, output_dir),
        plot_shap_importance(run_dir, output_dir, top_n),
        plot_protective_shap_importance(run_dir, output_dir, top_n),
        plot_sample_rejected_pole_drivers(run_dir, output_dir, top_n, row_index=row_index),
    ]
    plot_paths.extend(path for path in optional_paths if path is not None)
    return plot_paths


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create plot images for a completed modeling run."
    )
    parser.add_argument("run_dir", type=Path, help="Path to artifacts/modeling_runs/<run_id>")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--top-n", type=int, default=DEFAULT_TOP_N)
    parser.add_argument("--row-index", type=int, default=None)
    args = parser.parse_args()

    outputs = visualize_model_run(
        run_dir=args.run_dir,
        output_dir=args.output_dir,
        top_n=args.top_n,
        row_index=args.row_index,
    )
    print("visualization artifacts written:")
    for path in outputs:
        print(f"- {path}")


if __name__ == "__main__":
    main()
