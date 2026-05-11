from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path

from src.pole_inspection.utils.policy_helpers import (
    CONFIG_DIR,
    config_fingerprint,
    file_sha256,
    git_provenance,
)


DEFAULT_MODEL_TRAINING_CONFIG = CONFIG_DIR / "model_training.json"
DEFAULT_PROMOTION_OUTPUT_ROOT = Path("artifacts/model_promotions")
PROMOTION_MANIFEST_FILE = "promotion_manifest.json"


@dataclass
class SearchPromotionSource:
    """Resolved search artifacts used to promote one model configuration."""

    search_dir: Path
    summary_path: Path
    best_params_path: Path
    best_threshold_path: Path
    summary: dict
    best_params: dict
    best_threshold: dict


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


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(f"{path.name}.tmp")
    if temp_path.exists():
        temp_path.unlink()
    with temp_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=_json_safe)
    temp_path.replace(path)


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


def resolve_search_promotion_source(
    search_dir: Path | None = None,
    summary_path: Path | None = None,
    best_params_path: Path | None = None,
    best_threshold_path: Path | None = None,
) -> SearchPromotionSource:
    """Resolve the search result files required to promote tuned defaults."""
    if search_dir is None and summary_path is None:
        raise ValueError("Provide search_dir or summary_path to promote a tuned model.")

    if search_dir is None:
        search_dir = Path(summary_path).resolve().parent
    else:
        search_dir = Path(search_dir).resolve()

    summary_path = Path(summary_path) if summary_path is not None else search_dir / "summary.json"
    best_params_path = (
        Path(best_params_path) if best_params_path is not None else search_dir / "best_params.json"
    )
    best_threshold_path = (
        Path(best_threshold_path)
        if best_threshold_path is not None
        else search_dir / "best_threshold.json"
    )

    for path in (summary_path, best_params_path, best_threshold_path):
        if not path.exists():
            raise FileNotFoundError(f"Required promotion artifact not found: {path}")

    summary = _read_json(summary_path)
    best_params = _read_json(best_params_path)
    best_threshold = _read_json(best_threshold_path)

    if "selected_threshold" not in best_threshold:
        raise KeyError("best_threshold.json is missing selected_threshold.")
    if not best_params:
        raise ValueError("best_params.json is empty.")

    return SearchPromotionSource(
        search_dir=search_dir,
        summary_path=summary_path,
        best_params_path=best_params_path,
        best_threshold_path=best_threshold_path,
        summary=summary,
        best_params=best_params,
        best_threshold=best_threshold,
    )


def _promotion_metadata(source: SearchPromotionSource) -> dict:
    best_candidate = source.summary.get("best_candidate", {})
    validation = best_candidate.get("validation", {})
    test = best_candidate.get("test", {})
    return {
        "promoted_at_utc": _utc_now_iso(),
        "promoted_from_search_run": str(source.search_dir),
        "search_summary_path": str(source.summary_path),
        "best_params_path": str(source.best_params_path),
        "best_threshold_path": str(source.best_threshold_path),
        "candidate_id": best_candidate.get("candidate_id"),
        "precision_constraint_met": source.best_threshold.get("precision_constraint_met"),
        "used_precision_fallback": source.best_threshold.get("used_precision_fallback"),
        "validation": validation,
        "test": test,
    }


def build_promoted_model_training_defaults(source: SearchPromotionSource) -> dict:
    """Build the new model_training_defaults payload from a search result."""
    return {
        "threshold": float(source.best_threshold["selected_threshold"]),
        "xgboost_params": dict(source.best_params),
        "promotion_metadata": _promotion_metadata(source),
    }


def promote_search_result(
    search_dir: Path | None = None,
    summary_path: Path | None = None,
    best_params_path: Path | None = None,
    best_threshold_path: Path | None = None,
    config_path: Path = DEFAULT_MODEL_TRAINING_CONFIG,
    promotion_output_root: Path = DEFAULT_PROMOTION_OUTPUT_ROOT,
) -> dict:
    """Promote the best tuned model into model_training.json and record an audit trail."""
    source = resolve_search_promotion_source(
        search_dir=search_dir,
        summary_path=summary_path,
        best_params_path=best_params_path,
        best_threshold_path=best_threshold_path,
    )
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Model training config not found: {config_path}")

    run_dir = _make_run_dir(promotion_output_root)
    previous_config = _read_json(config_path)
    existing_defaults = dict(previous_config.get("model_training_defaults", {}))
    promoted_defaults = build_promoted_model_training_defaults(source)
    updated_defaults = {
        **{
            key: value
            for key, value in existing_defaults.items()
            if key not in {"threshold", "xgboost_params", "promotion_metadata"}
        },
        **promoted_defaults,
    }
    updated_config = {
        **previous_config,
        "model_training_defaults": updated_defaults,
    }

    config_root = config_path.parent
    manifest = {
        "run_directory": str(run_dir),
        "started_at_utc": _utc_now_iso(),
        "status": "running",
        "config_path": str(config_path),
        "search_dir": str(source.search_dir),
        "summary_path": str(source.summary_path),
        "best_params_path": str(source.best_params_path),
        "best_threshold_path": str(source.best_threshold_path),
        "config_fingerprint_before": config_fingerprint(config_root),
        "code_provenance": git_provenance(),
        "outputs": {
            "previous_config_snapshot": str(run_dir / "model_training.before.json"),
            "updated_config_snapshot": str(run_dir / "model_training.after.json"),
            "promotion_manifest_path": str(run_dir / PROMOTION_MANIFEST_FILE),
        },
    }
    _write_json(run_dir / PROMOTION_MANIFEST_FILE, manifest)

    try:
        _write_json(run_dir / "model_training.before.json", previous_config)
        _atomic_write_json(config_path, updated_config)
        _write_json(run_dir / "model_training.after.json", updated_config)

        completed = {
            **manifest,
            "status": "completed",
            "completed_at_utc": _utc_now_iso(),
            "promoted_threshold": promoted_defaults["threshold"],
            "promoted_xgboost_params": promoted_defaults["xgboost_params"],
            "promotion_metadata": promoted_defaults["promotion_metadata"],
            "config_sha256_before": file_sha256(run_dir / "model_training.before.json"),
            "config_sha256_after": file_sha256(config_path),
            "config_fingerprint_after": config_fingerprint(config_root),
        }
        _write_json(run_dir / PROMOTION_MANIFEST_FILE, completed)
        return {
            "run_directory": str(run_dir),
            "promotion_manifest_path": str(run_dir / PROMOTION_MANIFEST_FILE),
            "config_path": str(config_path),
            "search_dir": str(source.search_dir),
            "threshold": promoted_defaults["threshold"],
            "xgboost_params": promoted_defaults["xgboost_params"],
        }
    except Exception as exc:
        failed = {
            **manifest,
            "status": "failed",
            "completed_at_utc": _utc_now_iso(),
            "error": str(exc),
        }
        _write_json(run_dir / PROMOTION_MANIFEST_FILE, failed)
        raise
