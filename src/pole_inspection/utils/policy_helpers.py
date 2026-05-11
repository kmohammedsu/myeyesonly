from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import subprocess

import numpy as np
import pandas as pd


REPORT_COLUMNS = [
    "column_name",
    "issue_type",
    "raw_value",
    "normalized_value",
    "count",
    "example_source_file",
    "example_source_sheet",
]

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = PACKAGE_ROOT / "config"
ARTIFACTS_DIR = Path("artifacts")
PIPELINE_ARTIFACTS_DIR = ARTIFACTS_DIR / "pipeline_runs"
REPO_ROOT = PACKAGE_ROOT.parent.parent


def default_pipeline_audit_output_path(output_path: Path) -> Path:
    return PIPELINE_ARTIFACTS_DIR / f"{output_path.stem}_audit.csv"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def config_fingerprint(config_root: Path | str | None = None) -> dict:
    config_root = Path(config_root) if config_root is not None else CONFIG_DIR
    files = sorted(
        path
        for path in config_root.rglob("*")
        if path.is_file() and path.suffix.lower() in {".json", ".csv"}
    )
    file_hashes = {
        path.relative_to(config_root).as_posix(): file_sha256(path)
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


def git_provenance(repo_root: Path | str | None = None) -> dict:
    repo_root = Path(repo_root) if repo_root is not None else REPO_ROOT
    provenance = {
        "repo_root": str(repo_root),
        "available": False,
    }

    def _run_git(*args: str) -> str:
        completed = subprocess.run(
            ["git", *args],
            cwd=repo_root,
            check=True,
            capture_output=True,
            text=True,
        )
        return completed.stdout.strip()

    try:
        head_commit = _run_git("rev-parse", "HEAD")
        branch = _run_git("rev-parse", "--abbrev-ref", "HEAD")
        status = _run_git("status", "--short")
        provenance.update(
            {
                "available": True,
                "head_commit": head_commit,
                "head_commit_short": head_commit[:12],
                "branch": branch,
                "is_dirty": bool(status),
            }
        )
    except Exception as exc:
        provenance["error"] = str(exc)

    return provenance


def load_policies(config_dir: Path | str | None = None) -> dict:
    config_path = Path(config_dir) if config_dir is not None else CONFIG_DIR
    index_path = config_path if config_path.is_file() else config_path / "policies.json"
    config_root = index_path.parent
    index = json.loads(index_path.read_text(encoding="utf-8"))

    if "include_files" not in index:
        return index

    policies: dict = {}
    for file_name in index["include_files"]:
        part_path = config_root / file_name
        part = json.loads(part_path.read_text(encoding="utf-8"))
        overlapping_keys = set(policies).intersection(part)
        if overlapping_keys:
            keys = ", ".join(sorted(overlapping_keys))
            raise ValueError(f"Duplicate policy keys across config files: {keys}")
        policies.update(part)
    return policies


def make_safe_colname(name: str) -> str:
    s = str(name).strip().lower()
    s = s.replace('"', "").replace("'", "")
    s = s.replace("/", "_").replace("\\", "_")
    s = s.replace("&", "and")
    s = re.sub(r"\s+", "_", s)
    s = re.sub(r"[^a-z0-9_]", "_", s)
    s = re.sub(r"_+", "_", s)
    return s.strip("_")


def strip_dot_zero(x):
    s = str(x).strip()
    if re.fullmatch(r"-?\d+\.0", s):
        return str(int(float(s)))
    return x


def normalize_lookup_token(value):
    if pd.isna(value):
        return None
    s = str(value).strip().lower()
    s = re.sub(r"\s+", " ", s)
    if s in ("", "nan", "none", "null"):
        return None
    return s


def normalize_circuit_token(value):
    s = normalize_lookup_token(value)
    if s is None:
        return None
    s = re.sub(r"\s*->\s*.*$", "", s)
    return s.strip()


PREPROCESSORS = {
    "generic_lookup": normalize_lookup_token,
    "circuit_name": normalize_circuit_token,
}


def get_preprocessor(name: str):
    if name not in PREPROCESSORS:
        raise KeyError(f"Unknown preprocessor: {name}")
    return PREPROCESSORS[name]


def load_mapping_csv(path: Path, preprocessor_name: str = "generic_lookup") -> dict[str, str]:
    preprocessor = get_preprocessor(preprocessor_name)
    df = pd.read_csv(path)
    mapping: dict[str, str] = {}
    for _, row in df.iterrows():
        raw_value = row["raw_value"]
        canonical_value = row["canonical_value"]
        key = preprocessor(raw_value)
        if key is None:
            continue
        mapping[key] = canonical_value
    return mapping


def apply_categorical_map(
    series: pd.Series,
    mapping: dict[str, str],
    preprocessor_name: str = "generic_lookup",
    passthrough: bool = True,
    passthrough_transform: str | None = None,
) -> tuple[pd.Series, pd.Series]:
    preprocessor = get_preprocessor(preprocessor_name)
    out = series.astype(object).copy()
    status = pd.Series(index=series.index, dtype="object")

    for idx, value in series.items():
        key = preprocessor(value)
        if key is None:
            out.at[idx] = np.nan
            status.at[idx] = "null"
        elif key in mapping:
            out.at[idx] = mapping[key]
            status.at[idx] = "mapped"
        else:
            if passthrough:
                fallback_value = str(value).strip()
                if passthrough_transform == "title":
                    fallback_value = fallback_value.title()
                out.at[idx] = fallback_value
                status.at[idx] = "passthrough"
            else:
                out.at[idx] = np.nan
                status.at[idx] = "unmapped"

    return out, status


def apply_binary_policy(
    series: pd.Series,
    truthy: list[str],
    falsy: list[str],
    output_true: str = "yes",
    output_false: str = "no",
    special_map: dict[str, str] | None = None,
    preserve_unknown: bool = True,
    preprocessor_name: str = "generic_lookup",
) -> tuple[pd.Series, pd.Series]:
    preprocessor = get_preprocessor(preprocessor_name)
    truthy_keys = {preprocessor(v) for v in truthy}
    falsy_keys = {preprocessor(v) for v in falsy}
    special_lookup = {
        preprocessor(k): v
        for k, v in (special_map or {}).items()
        if preprocessor(k) is not None
    }

    out = series.astype(object).copy()
    status = pd.Series(index=series.index, dtype="object")

    for idx, value in series.items():
        key = preprocessor(value)
        if key is None:
            out.at[idx] = np.nan
            status.at[idx] = "null"
        elif key in special_lookup:
            out.at[idx] = special_lookup[key]
            status.at[idx] = "special_map"
        elif key in truthy_keys:
            out.at[idx] = output_true
            status.at[idx] = "mapped_true"
        elif key in falsy_keys:
            out.at[idx] = output_false
            status.at[idx] = "mapped_false"
        else:
            out.at[idx] = str(value).strip() if preserve_unknown else np.nan
            status.at[idx] = "unmapped"

    return out, status


def apply_numeric_policy(
    series: pd.Series,
    replacements: dict[str, str | None],
    dtype: str | None = None,
    min_value: float | None = None,
    max_value: float | None = None,
    preprocessor_name: str = "generic_lookup",
) -> tuple[pd.Series, pd.Series]:
    preprocessor = get_preprocessor(preprocessor_name)
    replacement_lookup = {
        preprocessor(k): v
        for k, v in replacements.items()
        if preprocessor(k) is not None
    }

    numeric_values = pd.Series(index=series.index, dtype="float64")
    status = pd.Series(index=series.index, dtype="object")

    for idx, value in series.items():
        key = preprocessor(value)
        if key is None:
            numeric_values.at[idx] = np.nan
            status.at[idx] = "null"
            continue

        candidate = replacement_lookup.get(key, key)
        if candidate is None:
            numeric_values.at[idx] = np.nan
            status.at[idx] = "mapped_to_null"
            continue

        num = pd.to_numeric(pd.Series([candidate]), errors="coerce").iloc[0]
        if pd.isna(num):
            numeric_values.at[idx] = np.nan
            status.at[idx] = "invalid_numeric"
            continue

        if min_value is not None and num < min_value:
            numeric_values.at[idx] = np.nan
            status.at[idx] = "out_of_range"
            continue

        if max_value is not None and num > max_value:
            numeric_values.at[idx] = np.nan
            status.at[idx] = "out_of_range"
            continue

        numeric_values.at[idx] = num
        status.at[idx] = "mapped" if key in replacement_lookup else "parsed"

    if dtype:
        if dtype == "Int64":
            numeric_values = numeric_values.astype("Int64")
        else:
            numeric_values = numeric_values.astype(dtype)

    return numeric_values, status


def group_rare_categories(
    series: pd.Series,
    threshold: int,
    other_label: str = "Other",
    keep_values: list[str] | None = None,
) -> tuple[pd.Series, list[str]]:
    keep_set = set(keep_values or [])
    counts = series.value_counts(dropna=True)
    rare_values = [value for value in counts[counts < threshold].index if value not in keep_set]
    return series.replace(rare_values, other_label), rare_values


def build_issue_report(
    df: pd.DataFrame,
    column_name: str,
    raw_series: pd.Series,
    normalized_series: pd.Series,
    status_series: pd.Series,
    issue_statuses: set[str],
) -> pd.DataFrame:
    mask = status_series.isin(issue_statuses)
    if not mask.any():
        return pd.DataFrame(columns=REPORT_COLUMNS)

    report_df = pd.DataFrame(
        {
            "column_name": column_name,
            "issue_type": status_series[mask].astype(str),
            "raw_value": raw_series[mask].astype(str),
            "normalized_value": normalized_series[mask].astype(str),
            "example_source_file": (
                df.loc[mask, "source_file"].astype(str) if "source_file" in df.columns else ""
            ),
            "example_source_sheet": (
                df.loc[mask, "source_sheet"].astype(str) if "source_sheet" in df.columns else ""
            ),
        }
    )

    report_df = (
        report_df.groupby(
            [
                "column_name",
                "issue_type",
                "raw_value",
                "normalized_value",
                "example_source_file",
                "example_source_sheet",
            ],
            dropna=False,
        )
        .size()
        .reset_index(name="count")
        .sort_values(["column_name", "count"], ascending=[True, False])
    )
    return report_df[REPORT_COLUMNS]


def build_status_summary(
    column_name: str,
    status_series: pd.Series,
    non_null_mask: pd.Series | None = None,
    warn_rate: float | None = None,
    fail_rate: float | None = None,
) -> dict:
    non_null_mask = non_null_mask if non_null_mask is not None else status_series != "null"
    denominator = int(non_null_mask.sum())
    issue_count = int(status_series.isin({"unmapped", "invalid_numeric", "out_of_range"}).sum())
    issue_rate = (issue_count / denominator) if denominator else 0.0

    level = "ok"
    if issue_count > 0 and fail_rate is not None and issue_rate >= fail_rate:
        level = "fail"
    elif issue_count > 0 and warn_rate is not None and issue_rate >= warn_rate:
        level = "warn"

    return {
        "column_name": column_name,
        "non_null_count": denominator,
        "issue_count": issue_count,
        "issue_rate": round(issue_rate, 6),
        "validation_level": level,
        "status_breakdown": status_series.value_counts(dropna=False).to_dict(),
    }
