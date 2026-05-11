"""
Stage 1 split from preprocess.py: broad cleaning and standardization.

Reads the duplicate-removed local CSV, applies global normalization plus
representation-level cleaning, and writes an intermediate CSV for the next stage.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re

import numpy as np
import pandas as pd
from pyproj import Transformer

from src.pole_inspection.utils.policy_helpers import (
    PACKAGE_ROOT,
    apply_binary_policy,
    apply_categorical_map,
    apply_numeric_policy,
    default_pipeline_audit_output_path,
    load_policies,
    load_mapping_csv,
    make_safe_colname,
    strip_dot_zero,
)


DEFAULT_INPUT = Path("data/processed/1_extracted_normalized.csv")
DEFAULT_OUTPUT = Path("data/processed/2_clean_standardized.csv")
AUDIT_COLUMNS = [
    "stage_name",
    "policy_type",
    "column_name",
    "issue_type",
    "raw_value",
    "mapped_value",
    "count",
    "example_source_file",
    "example_source_sheet",
]
CONFIG_ROOT = PACKAGE_ROOT
POLICIES = load_policies()
CATEGORICAL_POLICIES = POLICIES["categorical_maps"]
BINARY_FIELD_POLICIES = POLICIES["binary_fields"]
NUMERIC_FIELD_POLICIES = POLICIES["numeric_fields"]
POLE_CLASS_MAP = POLICIES["pole_class_map"]
ROW_FILTERS = POLICIES["row_filters"]

ESTIMATED_REMAINING_STRENGTH = "estimated_remaining_strength_groundline"
GROUNDLINE_CIRCUMFERENCE = "groundline_circumference_in"
POLE_NOT_INSPECTED = "pole_not_inspected"
SHELL_THICKNESS = "shell_thickness_in"
SHELL_ROT_DEPTH = "shell_rot_depth_in"
CIRCUIT_NAME = "circuit_name"
POLE_TOP_INTEGRITY = "pole_top_integrity"
SAP_NOTIFICATION = "sap_notification"
ORIGINAL_TREATMENT = "original_treatment"
POLE_CLASS = "pole_class"
INSTALL_POLE_NUMBER = "install_pole_number"
X_COORDINATES = "x_coordinates"
Y_COORDINATES = "y_coordinates"

def clean_shell_thickness(val):
    if pd.isna(val):
        return float("nan")
    val = str(val).strip()
    if val.lower() == "nan":
        return float("nan")
    val = val.replace('"', "").strip()
    if "/" in val and "-" not in val:
        try:
            parts = val.split("/")
            return float(parts[0]) / float(parts[1])
        except (ValueError, ZeroDivisionError):
            return float("nan")
    if re.search(r"\d{4}-\d{2}-\d{2}", val):
        return float("nan")
    try:
        result = float(val)
        if result > 100:
            return float("nan")
        return result
    except ValueError:
        return float("nan")


def clean_shell_rot_depth(val):
    if pd.isna(val):
        return float("nan")
    val = str(val).strip()
    if val == "":
        return float("nan")
    val = val.replace('"', "").strip()
    val = val.rstrip("-").strip()
    if val == "o":
        return 0.0
    if val == "00":
        return 0.0
    if val == "100":
        return 0.0
    if re.search(r"[a-df-z]", val):
        return float("nan")
    if "/" in val:
        try:
            parts = val.split("/")
            return float(parts[0]) / float(parts[1])
        except (ValueError, ZeroDivisionError):
            return float("nan")
    try:
        return float(val)
    except ValueError:
        return float("nan")


def normalize_circuit(name):
    if not isinstance(name, str) or name.strip().lower() in ("nan", ""):
        return name
    s = name.strip().lower()
    s = re.sub(r"[\s_]+", " ", s)
    s = re.sub(r"\s*->\s*.*$", "", s)
    return s.strip()


def default_audit_output_path(output_path: Path) -> Path:
    return default_pipeline_audit_output_path(output_path)


def _empty_audit() -> pd.DataFrame:
    return pd.DataFrame(columns=AUDIT_COLUMNS)


def _has_text(value: object) -> bool:
    if pd.isna(value):
        return False
    text = str(value).strip().lower()
    return bool(text) and text not in {"nan", "none", "null", "<na>", "nat"}


def _audit_rows(
    df: pd.DataFrame,
    mask: pd.Series,
    policy_type: str,
    column_name: str,
    issue_type: str,
    raw_series: pd.Series,
    mapped_value: str,
) -> pd.DataFrame:
    mask = mask.fillna(False)
    if not mask.any():
        return _empty_audit()

    audit = pd.DataFrame(
        {
            "stage_name": "preprocess_clean_standardize",
            "policy_type": policy_type,
            "column_name": column_name,
            "issue_type": issue_type,
            "raw_value": raw_series.loc[mask].astype(str),
            "mapped_value": mapped_value,
            "example_source_file": (
                df.loc[mask, "source_file"].astype(str)
                if "source_file" in df.columns
                else ""
            ),
            "example_source_sheet": (
                df.loc[mask, "source_sheet"].astype(str)
                if "source_sheet" in df.columns
                else ""
            ),
        }
    )

    group_cols = [
        "stage_name",
        "policy_type",
        "column_name",
        "issue_type",
        "raw_value",
        "mapped_value",
    ]
    audit = (
        audit.groupby(group_cols, dropna=False)
        .agg(
            count=("raw_value", "size"),
            example_source_file=("example_source_file", "first"),
            example_source_sheet=("example_source_sheet", "first"),
        )
        .reset_index()
        .sort_values(["policy_type", "column_name", "issue_type", "count"], ascending=[True, True, True, False])
    )
    return audit[AUDIT_COLUMNS]


def write_clean_standardize_audit(
    audit_frames: list[pd.DataFrame],
    output_path: Path,
) -> pd.DataFrame:
    audit = (
        pd.concat(audit_frames, ignore_index=True)
        if audit_frames
        else _empty_audit()
    )
    if audit.empty:
        audit = _empty_audit()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    audit.to_csv(output_path, index=False)
    return audit

def load_categorical_policy(column_name: str) -> dict:
    return CATEGORICAL_POLICIES[column_name]


def apply_configured_categorical_map(series: pd.Series, column_name: str) -> pd.Series:
    policy = load_categorical_policy(column_name)
    mapping = load_mapping_csv(
        CONFIG_ROOT / policy["mapping_file"],
        preprocessor_name=policy.get("preprocessor", "generic_lookup"),
    )
    mapped, _ = apply_categorical_map(
        series,
        mapping,
        preprocessor_name=policy.get("preprocessor", "generic_lookup"),
        passthrough=policy.get("passthrough", True),
        passthrough_transform=policy.get("passthrough_transform"),
    )
    return mapped


def apply_configured_binary_policy(series: pd.Series, column_name: str) -> pd.Series:
    policy = BINARY_FIELD_POLICIES[column_name]
    mapped, _ = apply_binary_policy(
        series,
        truthy=policy["truthy"],
        falsy=policy["falsy"],
        output_true=policy.get("output_true", "yes"),
        output_false=policy.get("output_false", "no"),
        special_map=policy.get("special_map"),
        preserve_unknown=policy.get("preserve_unknown", True),
    )
    return mapped


def apply_configured_numeric_policy(series: pd.Series, column_name: str) -> pd.Series:
    policy = NUMERIC_FIELD_POLICIES[column_name]
    mapped, _ = apply_numeric_policy(
        series,
        replacements=policy["replacements"],
        dtype=policy.get("dtype"),
        min_value=policy.get("min_value"),
        max_value=policy.get("max_value"),
    )
    return mapped


def apply_configured_row_filters(
    df: pd.DataFrame,
    audit_frames: list[pd.DataFrame] | None = None,
) -> pd.DataFrame:
    filtered = df

    install_excludes = ROW_FILTERS.get("install_pole_number_exclude", [])
    if install_excludes:
        mask = filtered[INSTALL_POLE_NUMBER].isin(install_excludes)
        if audit_frames is not None:
            audit_frames.append(
                _audit_rows(
                    filtered,
                    mask,
                    "row_filter",
                    INSTALL_POLE_NUMBER,
                    "row_excluded_install_pole_number",
                    filtered[INSTALL_POLE_NUMBER],
                    "excluded",
                )
            )
        filtered = filtered[~mask]

    for phrase in ROW_FILTERS.get("comment_contains_exclude_before_conditionals", []):
        mask = filtered["comments"].str.contains(phrase, na=False)
        if audit_frames is not None:
            audit_frames.append(
                _audit_rows(
                    filtered,
                    mask,
                    "row_filter",
                    "comments",
                    "row_excluded_comment_contains",
                    filtered["comments"],
                    "excluded",
                )
            )
        filtered = filtered[~mask]

    for rule in ROW_FILTERS.get("conditional_comment_excludes", []):
        comment_mask = filtered["comments"].str.contains(rule["contains"], na=False)
        unless_column = make_safe_colname(rule["unless_column"])
        unless_mask = filtered[unless_column] == rule["unless_value"]
        mask = comment_mask & ~unless_mask
        if audit_frames is not None:
            audit_frames.append(
                _audit_rows(
                    filtered,
                    mask,
                    "row_filter",
                    "comments",
                    "row_excluded_conditional_comment",
                    filtered["comments"],
                    "excluded",
                )
            )
        filtered = filtered[~mask]

    for phrase in ROW_FILTERS.get("comment_contains_exclude", []):
        mask = filtered["comments"].str.contains(phrase, na=False)
        if audit_frames is not None:
            audit_frames.append(
                _audit_rows(
                    filtered,
                    mask,
                    "row_filter",
                    "comments",
                    "row_excluded_comment_contains",
                    filtered["comments"],
                    "excluded",
                )
            )
        filtered = filtered[~mask]

    for value in ROW_FILTERS.get("comment_equals_exclude", []):
        mask = filtered["comments"] == value
        if audit_frames is not None:
            audit_frames.append(
                _audit_rows(
                    filtered,
                    mask,
                    "row_filter",
                    "comments",
                    "row_excluded_comment_equals",
                    filtered["comments"],
                    "excluded",
                )
            )
        filtered = filtered[~mask]

    return filtered


def run(
    input_path: Path = DEFAULT_INPUT,
    output_path: Path = DEFAULT_OUTPUT,
    audit_output_path: Path | None = None,
) -> pd.DataFrame:
    audit_output_path = audit_output_path or default_audit_output_path(output_path)
    audit_frames: list[pd.DataFrame] = []
    df = pd.read_csv(input_path, low_memory=False)
    # Extraction owns text normalization now, but CSV round-tripping can still
    # infer string-like numeric fields as floats.
    df = df.map(strip_dot_zero)
    df = df.map(lambda x: np.nan if x in {"nan", "<na>", "nat"} else x)

    df[ESTIMATED_REMAINING_STRENGTH] = apply_configured_numeric_policy(
        df[ESTIMATED_REMAINING_STRENGTH],
        ESTIMATED_REMAINING_STRENGTH,
    )

    df[GROUNDLINE_CIRCUMFERENCE] = apply_configured_numeric_policy(
        df[GROUNDLINE_CIRCUMFERENCE],
        GROUNDLINE_CIRCUMFERENCE,
    )
    df[POLE_NOT_INSPECTED] = apply_configured_binary_policy(
        df[POLE_NOT_INSPECTED],
        POLE_NOT_INSPECTED,
    )
    df["reject"] = apply_configured_binary_policy(
        df["reject"],
        "reject",
    )

    raw_shell_thickness = df[SHELL_THICKNESS].copy()
    df[SHELL_THICKNESS] = df[SHELL_THICKNESS].apply(clean_shell_thickness)
    audit_frames.append(
        _audit_rows(
            df,
            raw_shell_thickness.apply(_has_text) & df[SHELL_THICKNESS].isna(),
            "numeric_cleaning",
            SHELL_THICKNESS,
            "invalid_shell_thickness_to_null",
            raw_shell_thickness,
            "null",
        )
    )

    raw_shell_rot_depth = df[SHELL_ROT_DEPTH].copy()
    df[SHELL_ROT_DEPTH] = df[SHELL_ROT_DEPTH].apply(clean_shell_rot_depth)
    audit_frames.append(
        _audit_rows(
            df,
            raw_shell_rot_depth.apply(_has_text) & df[SHELL_ROT_DEPTH].isna(),
            "numeric_cleaning",
            SHELL_ROT_DEPTH,
            "invalid_shell_rot_depth_to_null",
            raw_shell_rot_depth,
            "null",
        )
    )

    df[CIRCUIT_NAME] = apply_configured_categorical_map(
        df[CIRCUIT_NAME].apply(normalize_circuit),
        CIRCUIT_NAME,
    )

    if POLE_TOP_INTEGRITY in df.columns:
        df[POLE_TOP_INTEGRITY] = apply_configured_categorical_map(
            df[POLE_TOP_INTEGRITY],
            POLE_TOP_INTEGRITY,
        )

    if SAP_NOTIFICATION in df.columns:
        df[SAP_NOTIFICATION] = df[SAP_NOTIFICATION].apply(
            lambda x: str(x).strip() if pd.notna(x) else x
        )

    if "species" in df.columns:
        df["species"] = apply_configured_categorical_map(df["species"], "species")

    if "manufacturer" in df.columns:
        df["manufacturer"] = apply_configured_categorical_map(df["manufacturer"], "manufacturer")

    if ORIGINAL_TREATMENT in df.columns:
        df[ORIGINAL_TREATMENT] = apply_configured_categorical_map(
            df[ORIGINAL_TREATMENT],
            ORIGINAL_TREATMENT,
        )

    if POLE_CLASS in df.columns:
        df[POLE_CLASS] = df[POLE_CLASS].replace(POLE_CLASS_MAP)

    df = apply_configured_row_filters(df, audit_frames=audit_frames)

    mask = (df[POLE_NOT_INSPECTED] == "yes") & (df[GROUNDLINE_CIRCUMFERENCE] < 20)
    audit_frames.append(
        _audit_rows(
            df,
            mask,
            "row_filter",
            GROUNDLINE_CIRCUMFERENCE,
            "row_excluded_not_inspected_low_circumference",
            df[GROUNDLINE_CIRCUMFERENCE],
            "excluded",
        )
    )
    df = df[~mask]

    mask1 = (df[POLE_NOT_INSPECTED] == "yes") & (df["reject"] != "yes")
    audit_frames.append(
        _audit_rows(
            df,
            mask1,
            "row_filter",
            POLE_NOT_INSPECTED,
            "row_excluded_not_inspected_not_rejected",
            df[POLE_NOT_INSPECTED],
            "excluded",
        )
    )
    df = df[~mask1]

    mask3 = (
        (df[GROUNDLINE_CIRCUMFERENCE] == 0)
        & (df[ESTIMATED_REMAINING_STRENGTH] == 0)
    )
    audit_frames.append(
        _audit_rows(
            df,
            mask3,
            "row_filter",
            GROUNDLINE_CIRCUMFERENCE,
            "row_excluded_zero_circumference_zero_strength",
            df[GROUNDLINE_CIRCUMFERENCE],
            "excluded",
        )
    )
    df = df[~mask3]

    low_circumference_mask = df[GROUNDLINE_CIRCUMFERENCE] < 18
    audit_frames.append(
        _audit_rows(
            df,
            low_circumference_mask,
            "numeric_cleaning",
            GROUNDLINE_CIRCUMFERENCE,
            "groundline_circumference_below_min_to_null",
            df[GROUNDLINE_CIRCUMFERENCE],
            "null",
        )
    )
    df.loc[low_circumference_mask, GROUNDLINE_CIRCUMFERENCE] = np.nan

    orig_x_col, orig_y_col = X_COORDINATES, Y_COORDINATES
    transformer = Transformer.from_crs("EPSG:2286", "EPSG:4326", always_xy=True)

    raw_coordinates = (
        "x="
        + df[orig_x_col].astype(str)
        + "; y="
        + df[orig_y_col].astype(str)
    )
    x = pd.to_numeric(df[orig_x_col], errors="coerce")
    y = pd.to_numeric(df[orig_y_col], errors="coerce")

    mask_deg = x.between(-180, 180) & y.between(-90, 90)
    mask_sp = x.notna() & y.notna() & ~mask_deg
    lon = pd.Series(index=df.index, dtype=float)
    lat = pd.Series(index=df.index, dtype=float)
    lon[mask_deg] = x[mask_deg]
    lat[mask_deg] = y[mask_deg]
    if mask_sp.any():
        lon_sp, lat_sp = transformer.transform(x[mask_sp].values, y[mask_sp].values)
        lon[mask_sp] = lon_sp
        lat[mask_sp] = lat_sp
    data_valid = lon.between(-180, 180) & lat.between(-90, 90)
    coordinate_input_mask = df[orig_x_col].apply(_has_text) | df[orig_y_col].apply(_has_text)
    audit_frames.append(
        _audit_rows(
            df,
            coordinate_input_mask & ~data_valid,
            "coordinate_cleaning",
            "longitude_latitude",
            "invalid_coordinates_to_null",
            raw_coordinates,
            "null",
        )
    )
    df["longitude"] = lon.where(data_valid)
    df["latitude"] = lat.where(data_valid)
    df = df.drop(columns=[orig_x_col, orig_y_col])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    write_clean_standardize_audit(audit_frames, audit_output_path)
    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--audit-output", type=Path, default=None)
    args = parser.parse_args()

    run(args.input, args.output, args.audit_output)
    print(f"wrote standardized intermediate to {args.output}")


if __name__ == "__main__":
    main()
