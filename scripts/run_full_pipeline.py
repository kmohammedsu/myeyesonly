from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.pole_inspection.modeling import (
    feature_engineering,
    feature_schema as modeling_features,
)
from src.pole_inspection.pipeline import (
    clean_standardize as preprocess_clean_standardize,
    comment_features as comment_category_features,
    extraction,
    shell_thickness as shell_thickness_clean,
    value_transform as preprocess_value_transform,
)
from src.pole_inspection.utils.policy_helpers import CONFIG_DIR, load_policies

ARTIFACTS_DIR = Path("artifacts")
CONFIG_ROOT = CONFIG_DIR
POLICIES = load_policies()
STAGE_VALIDATIONS = POLICIES.get("stage_validations", {})
AUDIT_THRESHOLDS = POLICIES.get("audit_thresholds", {})
FINAL_OUTPUT_CONTRACT = POLICIES.get("final_output_contract", {})
MODELING_OUTPUT_CONTRACT = POLICIES.get("modeling_output_contract", {})


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _default_manifest_path(final_output: Path) -> Path:
    return ARTIFACTS_DIR / "run_manifest.json"


def _default_validation_report_path(final_output: Path) -> Path:
    return ARTIFACTS_DIR / "validation_report.json"


def _default_run_root(final_output: Path) -> Path:
    return ARTIFACTS_DIR / "pipeline_runs"


def _default_extract_audit_output(extract_output: Path) -> Path:
    return extraction.default_audit_output_path(extract_output)


def _default_value_audit_output(value_output: Path) -> Path:
    return preprocess_value_transform.default_audit_output_path(value_output)


def _default_clean_audit_output(clean_output: Path) -> Path:
    return preprocess_clean_standardize.default_audit_output_path(clean_output)


def _default_comments_audit_output(comments_output: Path) -> Path:
    return comment_category_features.default_audit_output_path(comments_output)


def _default_shell_audit_output(final_output: Path) -> Path:
    return shell_thickness_clean.default_audit_output_path(final_output)


def _create_run_dir(run_root: Path) -> Path:
    run_root.mkdir(parents=True, exist_ok=True)
    base_name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = run_root / base_name
    counter = 1
    while run_dir.exists():
        run_dir = run_root / f"{base_name}_{counter}"
        counter += 1
    run_dir.mkdir()
    return run_dir


def _json_safe(value):
    if hasattr(value, "item"):
        try:
            return value.item()
        except ValueError:
            return str(value)
    return value


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _config_fingerprint(config_root: Path = CONFIG_ROOT) -> dict:
    files = sorted(
        path
        for path in config_root.rglob("*")
        if path.is_file() and path.suffix.lower() in {".json", ".csv"}
    )
    file_hashes = {
        path.relative_to(config_root).as_posix(): _file_sha256(path)
        for path in files
    }
    combined = hashlib.sha256()
    for relative_path, file_hash in file_hashes.items():
        combined.update(relative_path.encode("utf-8"))
        combined.update(b"\0")
        combined.update(file_hash.encode("ascii"))
        combined.update(b"\n")

    return {
        "config_root": str(config_root),
        "hash": combined.hexdigest(),
        "file_count": len(file_hashes),
        "files": file_hashes,
    }


def _null_rate_checks(stage_name: str, df, rules: dict) -> tuple[list[dict], list[dict], list[dict]]:
    results: list[dict] = []
    warnings: list[dict] = []
    failures: list[dict] = []

    for column_name, raw_rule in rules.items():
        if column_name not in df.columns:
            continue

        rule = raw_rule if isinstance(raw_rule, dict) else {"max": raw_rule}
        null_rate = float(df[column_name].isna().mean())
        result = {
            "column_name": column_name,
            "null_rate": round(null_rate, 6),
            "max_allowed": float(rule["max"]),
            "validation_level": "ok",
        }

        if null_rate > float(rule["max"]):
            issue = {
                "stage_name": stage_name,
                "issue_type": "null_rate",
                "column_name": column_name,
                "null_rate": round(null_rate, 6),
                "max_allowed": float(rule["max"]),
                "validation_level": rule.get("level", "fail"),
            }
            result["validation_level"] = issue["validation_level"]
            if issue["validation_level"] == "warn":
                warnings.append(issue)
            else:
                failures.append(issue)

        results.append(result)

    return results, warnings, failures


def _allowed_value_checks(stage_name: str, df, rules: dict) -> tuple[list[dict], list[dict], list[dict]]:
    results: list[dict] = []
    warnings: list[dict] = []
    failures: list[dict] = []

    for column_name, raw_rule in rules.items():
        if column_name not in df.columns:
            continue

        rule = raw_rule if isinstance(raw_rule, dict) else {"values": raw_rule}
        allowed_values = rule["values"]
        unexpected = df.loc[df[column_name].notna() & ~df[column_name].isin(allowed_values), column_name]
        unexpected_counts = unexpected.value_counts(dropna=False)
        result = {
            "column_name": column_name,
            "allowed_value_count": len(allowed_values),
            "unexpected_value_count": int(unexpected_counts.sum()),
            "validation_level": "ok",
        }

        if not unexpected_counts.empty:
            unexpected_values = [
                {"value": _json_safe(value), "count": int(count)}
                for value, count in unexpected_counts.head(10).items()
            ]
            issue = {
                "stage_name": stage_name,
                "issue_type": "unexpected_values",
                "column_name": column_name,
                "unexpected_value_count": int(unexpected_counts.sum()),
                "unexpected_values": unexpected_values,
                "validation_level": rule.get("level", "fail"),
            }
            result["validation_level"] = issue["validation_level"]
            result["unexpected_values"] = unexpected_values
            if issue["validation_level"] == "warn":
                warnings.append(issue)
            else:
                failures.append(issue)

        results.append(result)

    return results, warnings, failures


def _read_audit_counts(audit_path: Path) -> tuple[dict[str, int], dict[str, int]]:
    if not audit_path.exists():
        return {}, {}

    audit = pd.read_csv(audit_path)
    if audit.empty or "issue_type" not in audit.columns or "count" not in audit.columns:
        return {}, {}

    issue_counts = audit.groupby("issue_type")["count"].sum().astype(int).to_dict()
    audit_row_counts = audit.groupby("issue_type").size().astype(int).to_dict()
    return issue_counts, audit_row_counts


def _audit_threshold_checks(
    stage_name: str,
    audit_path: Path,
    row_count: int,
    rules: dict | None = None,
) -> tuple[list[dict], list[dict], list[dict]]:
    issue_counts, audit_row_counts = _read_audit_counts(audit_path)
    rules = rules if rules is not None else AUDIT_THRESHOLDS.get(stage_name, {})

    results: list[dict] = []
    warnings: list[dict] = []
    failures: list[dict] = []

    for audit_issue_type in sorted(set(issue_counts) | set(rules)):
        rule = rules.get(audit_issue_type, {})
        audit_count = int(issue_counts.get(audit_issue_type, 0))
        audit_rate = audit_count / row_count if row_count else 0.0
        validation_level = "info" if audit_count and not rule else "ok"

        fail_count = rule.get("fail_count")
        fail_rate = rule.get("fail_rate")
        warn_count = rule.get("warn_count")
        warn_rate = rule.get("warn_rate")

        failed = (
            (fail_count is not None and audit_count >= fail_count)
            or (fail_rate is not None and audit_rate >= fail_rate)
        )
        warned = (
            (warn_count is not None and audit_count >= warn_count)
            or (warn_rate is not None and audit_rate >= warn_rate)
        )

        if failed:
            validation_level = "fail"
        elif warned:
            validation_level = "warn"

        result = {
            "issue_type": audit_issue_type,
            "audit_count": audit_count,
            "audit_rate": round(audit_rate, 6),
            "audit_row_count": int(audit_row_counts.get(audit_issue_type, 0)),
            "warn_count": warn_count,
            "warn_rate": warn_rate,
            "fail_count": fail_count,
            "fail_rate": fail_rate,
            "validation_level": validation_level,
        }
        results.append(result)

        if validation_level in {"warn", "fail"}:
            issue = {
                "stage_name": stage_name,
                "issue_type": "audit_threshold",
                "audit_issue_type": audit_issue_type,
                "audit_count": audit_count,
                "audit_rate": round(audit_rate, 6),
                "validation_level": validation_level,
            }
            if validation_level == "warn":
                warnings.append(issue)
            else:
                failures.append(issue)

    return results, warnings, failures


def _add_audit_checks(stage_info: dict, audit_path: Path) -> list[dict]:
    audit_checks, audit_warnings, audit_failures = _audit_threshold_checks(
        stage_info["stage_name"],
        audit_path,
        stage_info["row_count"],
    )
    stage_info["audit_checks"] = audit_checks
    stage_info["validation_warnings"].extend(audit_warnings)
    return audit_failures


def _raise_audit_failures(stage_name: str, failures: list[dict]) -> None:
    if not failures:
        return

    messages = [
        (
            f"{issue['audit_issue_type']} audit rate {issue['audit_rate']:.6f} "
            f"with {issue['audit_count']:,} rows"
        )
        for issue in failures[:5]
    ]
    raise ValueError(f"{stage_name} failed audit thresholds: {'; '.join(messages)}")


def _numeric_column_checks(df, numeric_columns: list[str]) -> tuple[list[dict], list[dict]]:
    checks: list[dict] = []
    failures: list[dict] = []

    for column_name in numeric_columns:
        if column_name not in df.columns:
            continue

        raw = df[column_name]
        parsed = pd.to_numeric(raw, errors="coerce")
        non_numeric_count = int((raw.notna() & parsed.isna()).sum())
        check = {
            "column_name": column_name,
            "non_numeric_count": non_numeric_count,
            "validation_level": "ok",
        }
        if non_numeric_count:
            check["validation_level"] = "fail"
            failures.append(
                {
                    "issue_type": "non_numeric_values",
                    "column_name": column_name,
                    "non_numeric_count": non_numeric_count,
                }
            )
        checks.append(check)

    return checks, failures


def _validate_final_output(
    df,
    contract: dict | None = None,
    contract_name: str = "final output",
) -> dict:
    contract = contract if contract is not None else FINAL_OUTPUT_CONTRACT
    required_columns = contract.get("required_columns", [])
    missing_columns = [column for column in required_columns if column not in df.columns]
    row_count = int(len(df))
    min_row_count = int(contract.get("min_row_count", 1))

    allowed_value_checks, allowed_warnings, allowed_failures = _allowed_value_checks(
        "final_output_contract",
        df,
        contract.get("allowed_values", {}),
    )
    numeric_checks, numeric_failures = _numeric_column_checks(
        df,
        contract.get("numeric_columns", []),
    )

    failures: list[dict] = []
    if missing_columns:
        failures.append(
            {
                "issue_type": "missing_required_columns",
                "columns": missing_columns,
            }
        )
    if row_count < min_row_count:
        failures.append(
            {
                "issue_type": "row_count_below_min",
                "row_count": row_count,
                "min_row_count": min_row_count,
            }
        )
    failures.extend(allowed_failures)
    failures.extend(numeric_failures)

    result = {
        "row_count": row_count,
        "min_row_count": min_row_count,
        "required_columns_checked": required_columns,
        "missing_required_columns": missing_columns,
        "allowed_value_checks": allowed_value_checks,
        "numeric_column_checks": numeric_checks,
        "validation_warnings": allowed_warnings,
        "validation_level": "fail" if failures else "ok",
    }

    if failures:
        result["validation_failures"] = failures
        messages = []
        for failure in failures[:5]:
            if failure["issue_type"] == "missing_required_columns":
                messages.append("missing columns: " + ", ".join(failure["columns"][:5]))
            elif failure["issue_type"] == "row_count_below_min":
                messages.append(
                    f"row count {failure['row_count']:,} below minimum {failure['min_row_count']:,}"
                )
            elif failure["issue_type"] == "non_numeric_values":
                messages.append(
                    f"{failure['column_name']} has {failure['non_numeric_count']:,} non-numeric values"
                )
            else:
                messages.append(f"{failure['column_name']} failed allowed value check")
        raise ValueError(f"{contract_name} failed contract: {'; '.join(messages)}")

    return result


def _validate_stage(
    stage_name: str,
    df,
    required_columns: list[str],
    previous_row_count: int | None = None,
    validation_rules: dict | None = None,
) -> dict:
    if df.empty:
        raise ValueError(f"{stage_name} produced an empty dataframe.")

    missing_columns = [column for column in required_columns if column not in df.columns]
    if missing_columns:
        missing_str = ", ".join(missing_columns)
        raise ValueError(f"{stage_name} is missing required columns: {missing_str}")

    row_count = int(len(df))
    if previous_row_count is not None and row_count > previous_row_count:
        raise ValueError(
            f"{stage_name} increased row count from {previous_row_count:,} to {row_count:,}."
        )

    stage_rules = validation_rules if validation_rules is not None else STAGE_VALIDATIONS.get(stage_name, {})
    null_rate_checks, warning_issues, failure_issues = _null_rate_checks(
        stage_name,
        df,
        stage_rules.get("null_rate_max", {}),
    )
    allowed_value_checks, allowed_warnings, allowed_failures = _allowed_value_checks(
        stage_name,
        df,
        stage_rules.get("allowed_values", {}),
    )
    warning_issues.extend(allowed_warnings)
    failure_issues.extend(allowed_failures)

    if failure_issues:
        messages: list[str] = []
        for issue in failure_issues[:5]:
            if issue["issue_type"] == "null_rate":
                messages.append(
                    f"{issue['column_name']} null rate {issue['null_rate']:.6f} exceeds {issue['max_allowed']:.6f}"
                )
            else:
                sample_values = ", ".join(str(item["value"]) for item in issue["unexpected_values"][:3])
                messages.append(f"{issue['column_name']} has unexpected values: {sample_values}")
        raise ValueError(f"{stage_name} failed validation: {'; '.join(messages)}")

    return {
        "stage_name": stage_name,
        "row_count": row_count,
        "column_count": int(df.shape[1]),
        "required_columns_checked": required_columns,
        "null_rate_checks": null_rate_checks,
        "allowed_value_checks": allowed_value_checks,
        "validation_warnings": warning_issues,
    }


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def _write_manifest(manifest_path: Path, manifest: dict) -> None:
    _write_json(manifest_path, manifest)


def _build_validation_report(manifest: dict) -> dict:
    fingerprint = manifest.get("config_fingerprint", {})
    return {
        "run_directory": manifest.get("run_directory"),
        "status": manifest.get("status"),
        "generated_at_utc": _utc_now_iso(),
        "validation_warnings": manifest.get("validation_warnings", []),
        "error": manifest.get("error"),
        "config_fingerprint": {
            "hash": fingerprint.get("hash"),
            "file_count": fingerprint.get("file_count"),
        },
        "final_output_contract": manifest.get("final_output_contract"),
        "modeling_output_contract": manifest.get("modeling_output_contract"),
        "stages": [
            {
                "stage_name": stage.get("stage_name"),
                "row_count": stage.get("row_count"),
                "column_count": stage.get("column_count"),
                "null_rate_checks": stage.get("null_rate_checks", []),
                "allowed_value_checks": stage.get("allowed_value_checks", []),
                "audit_checks": stage.get("audit_checks", []),
                "validation_warnings": stage.get("validation_warnings", []),
            }
            for stage in manifest.get("stages", [])
        ],
    }


def _promote_file(source_path: Path, destination_path: Path) -> None:
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = destination_path.with_name(f"{destination_path.name}.tmp")
    if temp_path.exists():
        temp_path.unlink()
    shutil.copyfile(source_path, temp_path)
    temp_path.replace(destination_path)


def run(
    root: Path = extraction.DEFAULT_ROOT,
    extract_output: Path = extraction.DEFAULT_OUTPUT_CSV,
    extract_audit_output: Path | None = None,
    clean_output: Path = preprocess_clean_standardize.DEFAULT_OUTPUT,
    clean_audit_output: Path | None = None,
    value_output: Path = preprocess_value_transform.DEFAULT_OUTPUT,
    value_audit_output: Path | None = None,
    comments_output: Path = comment_category_features.DEFAULT_OUTPUT,
    comments_audit_output: Path | None = None,
    final_output: Path = shell_thickness_clean.DEFAULT_OUTPUT,
    shell_audit_output: Path | None = None,
    feature_output: Path = feature_engineering.DEFAULT_OUTPUT,
    modeling_output: Path = modeling_features.DEFAULT_OUTPUT,
    manifest_path: Path | None = None,
    validation_report_path: Path | None = None,
    run_root: Path | None = None,
) -> Path:
    manifest_path = manifest_path or _default_manifest_path(final_output)
    validation_report_path = validation_report_path or _default_validation_report_path(final_output)
    extract_audit_output = extract_audit_output or _default_extract_audit_output(extract_output)
    clean_audit_output = clean_audit_output or _default_clean_audit_output(clean_output)
    value_audit_output = value_audit_output or _default_value_audit_output(value_output)
    comments_audit_output = comments_audit_output or _default_comments_audit_output(comments_output)
    shell_audit_output = shell_audit_output or _default_shell_audit_output(final_output)
    run_root = run_root or _default_run_root(final_output)
    run_dir = _create_run_dir(run_root)

    staged_extract_output = run_dir / extract_output.name
    staged_extract_audit_output = run_dir / extract_audit_output.name
    staged_clean_output = run_dir / clean_output.name
    staged_clean_audit_output = run_dir / clean_audit_output.name
    staged_value_output = run_dir / value_output.name
    staged_value_audit_output = run_dir / value_audit_output.name
    staged_comments_output = run_dir / comments_output.name
    staged_comments_audit_output = run_dir / comments_audit_output.name
    staged_final_output = run_dir / final_output.name
    staged_shell_audit_output = run_dir / shell_audit_output.name
    staged_feature_output = run_dir / feature_output.name
    staged_modeling_output = run_dir / modeling_output.name
    staged_manifest_path = run_dir / manifest_path.name
    staged_validation_report_path = run_dir / validation_report_path.name

    manifest = {
        "run_directory": str(run_dir),
        "started_at_utc": _utc_now_iso(),
        "status": "running",
        "root": str(root),
        "config_fingerprint": _config_fingerprint(),
        "outputs": {
            "extract_output": str(extract_output),
            "extract_audit_output": str(extract_audit_output),
            "clean_output": str(clean_output),
            "clean_audit_output": str(clean_audit_output),
            "value_output": str(value_output),
            "value_audit_output": str(value_audit_output),
            "comments_output": str(comments_output),
            "comments_audit_output": str(comments_audit_output),
            "final_output": str(final_output),
            "shell_audit_output": str(shell_audit_output),
            "feature_output": str(feature_output),
            "modeling_output": str(modeling_output),
            "manifest_path": str(manifest_path),
            "validation_report_path": str(validation_report_path),
        },
        "staged_outputs": {
            "extract_output": str(staged_extract_output),
            "extract_audit_output": str(staged_extract_audit_output),
            "clean_output": str(staged_clean_output),
            "clean_audit_output": str(staged_clean_audit_output),
            "value_output": str(staged_value_output),
            "value_audit_output": str(staged_value_audit_output),
            "comments_output": str(staged_comments_output),
            "comments_audit_output": str(staged_comments_audit_output),
            "final_output": str(staged_final_output),
            "shell_audit_output": str(staged_shell_audit_output),
            "feature_output": str(staged_feature_output),
            "modeling_output": str(staged_modeling_output),
            "manifest_path": str(staged_manifest_path),
            "validation_report_path": str(staged_validation_report_path),
        },
        "stages": [],
    }

    previous_row_count: int | None = None

    try:
        extracted_df = extraction.run(
            root=root,
            output_csv=staged_extract_output,
            audit_output_path=staged_extract_audit_output,
        )
        stage_info = _validate_stage(
            "extraction",
            extracted_df,
            required_columns=["source_file", "source_sheet", "year", "comments"],
            previous_row_count=previous_row_count,
        )
        audit_failures = _add_audit_checks(stage_info, staged_extract_audit_output)
        manifest["stages"].append(stage_info)
        manifest.setdefault("validation_warnings", []).extend(stage_info["validation_warnings"])
        _raise_audit_failures(stage_info["stage_name"], audit_failures)
        previous_row_count = stage_info["row_count"]

        cleaned_df = preprocess_clean_standardize.run(
            input_path=staged_extract_output,
            output_path=staged_clean_output,
            audit_output_path=staged_clean_audit_output,
        )
        stage_info = _validate_stage(
            "preprocess_clean_standardize",
            cleaned_df,
            required_columns=[
                "source_file",
                "source_sheet",
                "year",
                "comments",
                "groundline_circumference_in",
                "shell_rot_depth_in",
                "shell_thickness_in",
            ],
            previous_row_count=previous_row_count,
        )
        audit_failures = _add_audit_checks(stage_info, staged_clean_audit_output)
        manifest["stages"].append(stage_info)
        manifest.setdefault("validation_warnings", []).extend(stage_info["validation_warnings"])
        _raise_audit_failures(stage_info["stage_name"], audit_failures)
        previous_row_count = stage_info["row_count"]

        value_df = preprocess_value_transform.run(
            input_path=staged_clean_output,
            output_path=staged_value_output,
            audit_output_path=staged_value_audit_output,
        )
        stage_info = _validate_stage(
            "preprocess_value_transform",
            value_df,
            required_columns=[
                "source_file",
                "source_sheet",
                "year",
                "comments",
                "reject",
                "groundline_circumference_in",
                "shell_rot_depth_in",
                "shell_thickness_in",
            ],
            previous_row_count=previous_row_count,
        )
        audit_failures = _add_audit_checks(stage_info, staged_value_audit_output)
        manifest["stages"].append(stage_info)
        manifest.setdefault("validation_warnings", []).extend(stage_info["validation_warnings"])
        _raise_audit_failures(stage_info["stage_name"], audit_failures)
        previous_row_count = stage_info["row_count"]

        comments_df = comment_category_features.run(
            input_path=staged_value_output,
            output_path=staged_comments_output,
            audit_output_path=staged_comments_audit_output,
        )
        stage_info = _validate_stage(
            "comment_category_features",
            comments_df,
            required_columns=[
                "source_file",
                "source_sheet",
                "year",
                "comments",
                "comment_categories",
                "comment_category_count",
            ],
            previous_row_count=previous_row_count,
        )
        audit_failures = _add_audit_checks(stage_info, staged_comments_audit_output)
        manifest["stages"].append(stage_info)
        manifest.setdefault("validation_warnings", []).extend(stage_info["validation_warnings"])
        _raise_audit_failures(stage_info["stage_name"], audit_failures)
        previous_row_count = stage_info["row_count"]

        final_df = shell_thickness_clean.run(
            input_path=staged_comments_output,
            output_path=staged_final_output,
            audit_output_path=staged_shell_audit_output,
        )
        stage_info = _validate_stage(
            "shell_thickness_clean",
            final_df,
            required_columns=[
                "source_file",
                "source_sheet",
                "year",
                "shell_rot_depth_status",
                "shell_rot_depth_in_clean",
                "shell_thickness_in_clean",
                "shell_thickness_status",
            ],
            previous_row_count=previous_row_count,
        )
        audit_failures = _add_audit_checks(stage_info, staged_shell_audit_output)
        manifest["stages"].append(stage_info)
        manifest.setdefault("validation_warnings", []).extend(stage_info["validation_warnings"])
        _raise_audit_failures(stage_info["stage_name"], audit_failures)
        previous_row_count = stage_info["row_count"]
        final_contract = _validate_final_output(final_df)
        manifest["final_output_contract"] = final_contract
        manifest.setdefault("validation_warnings", []).extend(final_contract["validation_warnings"])

        feature_df = feature_engineering.run(
            input_path=staged_final_output,
            output_path=staged_feature_output,
        )
        stage_info = _validate_stage(
            "feature_engineering",
            feature_df,
            required_columns=[
                "source_file",
                "source_sheet",
                "year",
                "horizontal_load",
                "fiber_strength_psi",
                "bending_capacity_ftlb",
                "damaged_bending_capacity_ftlb",
                "capacity_ratio",
                "pole_age",
            ],
            previous_row_count=previous_row_count,
        )
        manifest["stages"].append(stage_info)
        manifest.setdefault("validation_warnings", []).extend(stage_info["validation_warnings"])
        previous_row_count = stage_info["row_count"]

        modeling_df = modeling_features.run(
            input_path=staged_feature_output,
            output_path=staged_modeling_output,
        )
        stage_info = _validate_stage(
            "modeling_features",
            modeling_df,
            required_columns=[
                "source_file",
                "source_sheet",
                "year",
                "reject",
                "horizontal_load",
                "fiber_strength_psi",
                "bending_capacity_ftlb",
                "damaged_bending_capacity_ftlb",
                "capacity_ratio",
                "pole_age",
                "comment_damage_count",
                "comment_decay_count",
                "comment_hardware_issue_count",
                "shell_thickness_missing",
                "shell_rot_depth_missing",
            ],
            previous_row_count=previous_row_count,
        )
        manifest["stages"].append(stage_info)
        manifest.setdefault("validation_warnings", []).extend(stage_info["validation_warnings"])
        modeling_contract = _validate_final_output(
            modeling_df,
            MODELING_OUTPUT_CONTRACT,
            contract_name="modeling output",
        )
        manifest["modeling_output_contract"] = modeling_contract
        manifest.setdefault("validation_warnings", []).extend(modeling_contract["validation_warnings"])
        manifest["status"] = "completed"
        manifest["completed_at_utc"] = _utc_now_iso()
        _write_manifest(staged_manifest_path, manifest)
        _write_json(staged_validation_report_path, _build_validation_report(manifest))

        _promote_file(staged_extract_output, extract_output)
        _promote_file(staged_extract_audit_output, extract_audit_output)
        _promote_file(staged_clean_output, clean_output)
        _promote_file(staged_clean_audit_output, clean_audit_output)
        _promote_file(staged_value_output, value_output)
        _promote_file(staged_value_audit_output, value_audit_output)
        _promote_file(staged_comments_output, comments_output)
        _promote_file(staged_comments_audit_output, comments_audit_output)
        _promote_file(staged_final_output, final_output)
        _promote_file(staged_shell_audit_output, shell_audit_output)
        _promote_file(staged_feature_output, feature_output)
        _promote_file(staged_modeling_output, modeling_output)

        manifest["promoted_at_utc"] = _utc_now_iso()
        _write_manifest(staged_manifest_path, manifest)
        _write_json(staged_validation_report_path, _build_validation_report(manifest))
        _promote_file(staged_manifest_path, manifest_path)
        _promote_file(staged_validation_report_path, validation_report_path)
        return final_output
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["completed_at_utc"] = _utc_now_iso()
        manifest["error"] = str(exc)
        _write_manifest(staged_manifest_path, manifest)
        _write_json(staged_validation_report_path, _build_validation_report(manifest))
        raise


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the pole inspection pipeline from extraction through modeling-feature output."
    )
    parser.add_argument("--root", type=Path, default=extraction.DEFAULT_ROOT)
    parser.add_argument("--extract-output", type=Path, default=extraction.DEFAULT_OUTPUT_CSV)
    parser.add_argument("--extract-audit-output", type=Path, default=None)
    parser.add_argument(
        "--clean-output",
        type=Path,
        default=preprocess_clean_standardize.DEFAULT_OUTPUT,
    )
    parser.add_argument("--clean-audit-output", type=Path, default=None)
    parser.add_argument(
        "--value-output",
        type=Path,
        default=preprocess_value_transform.DEFAULT_OUTPUT,
    )
    parser.add_argument("--value-audit-output", type=Path, default=None)
    parser.add_argument(
        "--comments-output",
        type=Path,
        default=comment_category_features.DEFAULT_OUTPUT,
    )
    parser.add_argument("--comments-audit-output", type=Path, default=None)
    parser.add_argument("--final-output", type=Path, default=shell_thickness_clean.DEFAULT_OUTPUT)
    parser.add_argument("--shell-audit-output", type=Path, default=None)
    parser.add_argument("--feature-output", type=Path, default=feature_engineering.DEFAULT_OUTPUT)
    parser.add_argument("--modeling-output", type=Path, default=modeling_features.DEFAULT_OUTPUT)
    parser.add_argument("--manifest-path", type=Path, default=None)
    parser.add_argument("--validation-report-path", type=Path, default=None)
    parser.add_argument("--run-root", type=Path, default=None)
    args = parser.parse_args()

    run(
        root=args.root,
        extract_output=args.extract_output,
        extract_audit_output=args.extract_audit_output,
        clean_output=args.clean_output,
        clean_audit_output=args.clean_audit_output,
        value_output=args.value_output,
        value_audit_output=args.value_audit_output,
        comments_output=args.comments_output,
        comments_audit_output=args.comments_audit_output,
        final_output=args.final_output,
        shell_audit_output=args.shell_audit_output,
        feature_output=args.feature_output,
        modeling_output=args.modeling_output,
        manifest_path=args.manifest_path,
        validation_report_path=args.validation_report_path,
        run_root=args.run_root,
    )
    print(f"pipeline complete: {args.modeling_output}")


if __name__ == "__main__":
    main()
