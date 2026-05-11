"""
Stage 2 split from preprocess.py: column-specific value transformations.

Reads the standardized intermediate CSV, applies the original preprocess.py
value-mapping rules, then writes the final cleaned CSV for comparison.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re

import numpy as np
import pandas as pd

from src.pole_inspection.utils.policy_helpers import (
    apply_binary_policy,
    apply_numeric_policy,
    default_pipeline_audit_output_path,
    group_rare_categories,
    load_policies,
    normalize_lookup_token,
)

pd.set_option("future.no_silent_downcasting", True)


DEFAULT_INPUT = Path("data/processed/2_clean_standardized.csv")
DEFAULT_OUTPUT = Path("data/processed/3_value_transformed.csv")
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
BINARY_REVIEW_STATUSES = {"unmapped"}
NUMERIC_REVIEW_STATUSES = {"invalid_numeric", "out_of_range"}
SIMPLE_REPLACEMENT_REVIEW_STATUSES = {"unmatched_review"}
CUSTOM_REVIEW_STATUSES = {"invalid_numeric", "unmapped"}
RARE_CATEGORY_REVIEW_STATUSES = {"rare_grouped", "force_grouped"}
POLICIES = load_policies()
VALUE_TRANSFORM_POLICIES = POLICIES.get("value_transform", {})
SIMPLE_REPLACEMENT_POLICIES = VALUE_TRANSFORM_POLICIES.get("simple_replacements", {})
BINARY_FIELD_POLICIES = VALUE_TRANSFORM_POLICIES.get("binary_fields", {})
NUMERIC_FIELD_POLICIES = VALUE_TRANSFORM_POLICIES.get("numeric_fields", {})
CUSTOM_TRANSFORM_POLICIES = VALUE_TRANSFORM_POLICIES.get("custom_transforms", {})
RARE_CATEGORY_POLICIES = POLICIES.get(
    "rare_category_grouping",
    {},
)


def default_audit_output_path(output_path: Path) -> Path:
    return default_pipeline_audit_output_path(output_path)


def load_value_transform_policy(policy_group: dict, column_name: str) -> dict:
    return policy_group[column_name]


def _values_to_tokens(series: pd.Series) -> pd.Series:
    return series.map(normalize_lookup_token)


def _empty_audit() -> pd.DataFrame:
    return pd.DataFrame(columns=AUDIT_COLUMNS)


def build_policy_audit(
    df: pd.DataFrame,
    policy_type: str,
    column_name: str,
    raw_series: pd.Series,
    mapped_series: pd.Series,
    status_series: pd.Series,
    review_statuses: set[str],
) -> pd.DataFrame:
    mask = status_series.isin(review_statuses)
    if not mask.any():
        return _empty_audit()

    audit = pd.DataFrame(
        {
            "stage_name": "preprocess_value_transform",
            "policy_type": policy_type,
            "column_name": column_name,
            "issue_type": status_series.loc[mask].astype(str),
            "raw_value": raw_series.loc[mask].astype(str),
            "mapped_value": mapped_series.loc[mask].astype(str),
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
        .sort_values(["column_name", "issue_type", "count"], ascending=[True, True, False])
    )
    return audit[AUDIT_COLUMNS]


def write_policy_audit(audit_frames: list[pd.DataFrame], output_path: Path) -> pd.DataFrame:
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


def apply_transform_with_audit(
    df: pd.DataFrame,
    column_name: str,
    policy_type: str,
    transform,
    audit_frames: list[pd.DataFrame],
    review_statuses: set[str],
) -> None:
    raw = df[column_name].copy()
    mapped, status = transform(raw, column_name, return_status=True)
    df[column_name] = mapped
    audit_frames.append(
        build_policy_audit(
            df,
            policy_type=policy_type,
            column_name=column_name,
            raw_series=raw,
            mapped_series=mapped,
            status_series=status,
            review_statuses=review_statuses,
        )
    )


def apply_simple_replacement_policy(
    series: pd.Series,
    column_name: str,
    return_status: bool = False,
):
    policy = load_value_transform_policy(SIMPLE_REPLACEMENT_POLICIES, column_name)
    replacements = {
        key: value
        for key, value in policy.items()
        if key != "audit_unmatched_contains"
    }
    mapped = series.replace(replacements)

    tokens = _values_to_tokens(series)
    replacement_keys = {
        normalize_lookup_token(value)
        for value in replacements
        if normalize_lookup_token(value) is not None
    }
    status = pd.Series("unchanged", index=series.index, dtype="object")
    status.loc[tokens.isna()] = "null"
    status.loc[tokens.isin(replacement_keys)] = "replaced"

    review_terms = [
        str(term).lower()
        for term in policy.get("audit_unmatched_contains", [])
    ]
    if review_terms:
        review_hits = tokens.fillna("").apply(
            lambda value: any(term in value for term in review_terms)
        )
        review_mask = tokens.notna() & ~tokens.isin(replacement_keys) & review_hits
        status.loc[review_mask] = "unmatched_review"

    return (mapped, status) if return_status else mapped


def apply_binary_field_policy(
    series: pd.Series,
    column_name: str,
    return_status: bool = False,
):
    policy = load_value_transform_policy(BINARY_FIELD_POLICIES, column_name)
    mapped, status = apply_binary_policy(
        series,
        truthy=policy["truthy"],
        falsy=policy["falsy"],
        output_true=policy.get("output_true", "yes"),
        output_false=policy.get("output_false", "no"),
        special_map=policy.get("special_map"),
        preserve_unknown=policy.get("preserve_unknown", True),
    )
    dtype = policy.get("dtype")
    if dtype:
        mapped = mapped.astype(dtype)
    return (mapped, status) if return_status else mapped


def apply_numeric_field_policy(
    series: pd.Series,
    column_name: str,
    return_status: bool = False,
):
    policy = load_value_transform_policy(NUMERIC_FIELD_POLICIES, column_name)
    mapped, status = apply_numeric_policy(
        series,
        replacements=policy["replacements"],
        dtype=policy.get("dtype"),
        min_value=policy.get("min_value"),
        max_value=policy.get("max_value"),
    )
    return (mapped, status) if return_status else mapped


def apply_pole_length_policy(
    series: pd.Series,
    column_name: str = "pole_length_ft",
    return_status: bool = False,
):
    policy = load_value_transform_policy(CUSTOM_TRANSFORM_POLICIES, column_name)
    replacements = {value: np.nan for value in policy.get("null_values", [])}
    replaced = series.replace(replacements)
    mapped = pd.to_numeric(replaced, errors="coerce")

    tokens = _values_to_tokens(series)
    null_tokens = {
        normalize_lookup_token(value)
        for value in policy.get("null_values", [])
        if normalize_lookup_token(value) is not None
    }
    status = pd.Series("parsed", index=series.index, dtype="object")
    status.loc[tokens.isna()] = "null"
    status.loc[tokens.isin(null_tokens)] = "mapped_to_null"
    status.loc[tokens.notna() & ~tokens.isin(null_tokens) & mapped.isna()] = "invalid_numeric"

    round_to = policy.get("round_to")
    if round_to:
        mapped = (mapped / round_to).round() * round_to

    dtype = policy.get("dtype")
    if dtype:
        mapped = mapped.astype(dtype)
    return (mapped, status) if return_status else mapped


def apply_guy_marker_policy(
    series: pd.Series,
    column_name: str = "guy_marker_installation",
    return_status: bool = False,
):
    policy = load_value_transform_policy(CUSTOM_TRANSFORM_POLICIES, column_name)
    tokens = _values_to_tokens(series)
    status = pd.Series("unchanged", index=series.index, dtype="object")
    status.loc[tokens.isna()] = "null"

    mapped = series.copy().replace(policy.get("pre_replacements", {}))
    pre_keys = {
        normalize_lookup_token(value)
        for value in policy.get("pre_replacements", {})
        if normalize_lookup_token(value) is not None
    }
    status.loc[tokens.isin(pre_keys)] = "pre_replaced"

    collapse = policy.get("collapse_to")
    if collapse:
        collapse_mask = mapped.isin(collapse.get("values", []))
        mapped.loc[collapse_mask] = collapse["value"]
        status.loc[collapse_mask] = "collapsed"

    before_final = mapped.copy()
    mapped = mapped.replace(policy.get("final_replacements", {}))
    final_keys = {
        normalize_lookup_token(value)
        for value in policy.get("final_replacements", {})
        if normalize_lookup_token(value) is not None
    }
    status.loc[_values_to_tokens(before_final).isin(final_keys)] = "final_mapped"
    if policy.get("infer_objects", False):
        mapped = mapped.infer_objects(copy=False)

    status.loc[mapped.notna() & ~mapped.isin([0, 1])] = "unmapped"

    dtype = policy.get("dtype")
    if dtype:
        mapped = mapped.astype(dtype)
    return (mapped, status) if return_status else mapped


def load_rare_category_policy(column_name: str) -> dict:
    return RARE_CATEGORY_POLICIES[column_name]


def apply_rare_category_policy(
    series: pd.Series,
    column_name: str,
    return_status: bool = False,
):
    policy = load_rare_category_policy(column_name)
    grouped, rare_values = group_rare_categories(
        series,
        threshold=policy["threshold"],
        other_label=policy.get("other_label", "Other"),
        keep_values=policy.get("keep_values"),
    )
    status = pd.Series("kept", index=series.index, dtype="object")
    status.loc[series.isna()] = "null"
    status.loc[series.isin(rare_values)] = "rare_grouped"

    force_group_values = policy.get("force_group_values", [])
    if force_group_values:
        force_mask = grouped.isin(force_group_values)
        grouped = grouped.replace(force_group_values, policy.get("other_label", "Other"))
        status.loc[force_mask] = "force_grouped"
    return (grouped, status) if return_status else grouped


def run(
    input_path: Path = DEFAULT_INPUT,
    output_path: Path = DEFAULT_OUTPUT,
    audit_output_path: Path | None = None,
) -> pd.DataFrame:
    df = pd.read_csv(input_path, low_memory=False)
    audit_output_path = audit_output_path or default_audit_output_path(output_path)
    audit_frames: list[pd.DataFrame] = []

    apply_transform_with_audit(
        df,
        "construction_year_of_pole",
        "numeric_fields",
        apply_numeric_field_policy,
        audit_frames,
        NUMERIC_REVIEW_STATUSES,
    )

    apply_transform_with_audit(
        df,
        "equipment",
        "simple_replacements",
        apply_simple_replacement_policy,
        audit_frames,
        SIMPLE_REPLACEMENT_REVIEW_STATUSES,
    )

    apply_transform_with_audit(
        df,
        "existing_reinforcement",
        "binary_fields",
        apply_binary_field_policy,
        audit_frames,
        BINARY_REVIEW_STATUSES,
    )

    df["fumigant_of_vials"] = df["fumigant_of_vials"].astype("Int64")

    apply_transform_with_audit(
        df,
        "ground_wire",
        "simple_replacements",
        apply_simple_replacement_policy,
        audit_frames,
        SIMPLE_REPLACEMENT_REVIEW_STATUSES,
    )
    apply_transform_with_audit(
        df,
        "internal_flood",
        "numeric_fields",
        apply_numeric_field_policy,
        audit_frames,
        NUMERIC_REVIEW_STATUSES,
    )
    apply_transform_with_audit(
        df,
        "pole_wrap",
        "binary_fields",
        apply_binary_field_policy,
        audit_frames,
        BINARY_REVIEW_STATUSES,
    )
    apply_transform_with_audit(
        df,
        "physical_damage",
        "binary_fields",
        apply_binary_field_policy,
        audit_frames,
        BINARY_REVIEW_STATUSES,
    )
    apply_transform_with_audit(
        df,
        "reject_priority",
        "simple_replacements",
        apply_simple_replacement_policy,
        audit_frames,
        SIMPLE_REPLACEMENT_REVIEW_STATUSES,
    )
    apply_transform_with_audit(
        df,
        "reject",
        "binary_fields",
        apply_binary_field_policy,
        audit_frames,
        BINARY_REVIEW_STATUSES,
    )

    apply_transform_with_audit(
        df,
        "pole_length_ft",
        "custom_transforms",
        apply_pole_length_policy,
        audit_frames,
        CUSTOM_REVIEW_STATUSES,
    )

    apply_transform_with_audit(
        df,
        "removal_of_bo_from_pole",
        "binary_fields",
        apply_binary_field_policy,
        audit_frames,
        BINARY_REVIEW_STATUSES,
    )

    if "woodpecker_damage" in df.columns:
        apply_transform_with_audit(
            df,
            "woodpecker_damage",
            "binary_fields",
            apply_binary_field_policy,
            audit_frames,
            BINARY_REVIEW_STATUSES,
        )

    apply_transform_with_audit(
        df,
        "insecticide",
        "numeric_fields",
        apply_numeric_field_policy,
        audit_frames,
        NUMERIC_REVIEW_STATUSES,
    )
    apply_transform_with_audit(
        df,
        "pole_ground_integrity",
        "binary_fields",
        apply_binary_field_policy,
        audit_frames,
        BINARY_REVIEW_STATUSES,
    )

    apply_transform_with_audit(
        df,
        "install_pole_number",
        "binary_fields",
        apply_binary_field_policy,
        audit_frames,
        BINARY_REVIEW_STATUSES,
    )

    apply_transform_with_audit(
        df,
        "pole",
        "simple_replacements",
        apply_simple_replacement_policy,
        audit_frames,
        SIMPLE_REPLACEMENT_REVIEW_STATUSES,
    )

    apply_transform_with_audit(
        df,
        "guy_marker_installation",
        "custom_transforms",
        apply_guy_marker_policy,
        audit_frames,
        CUSTOM_REVIEW_STATUSES,
    )

    apply_transform_with_audit(
        df,
        "manufacturer",
        "rare_category_grouping",
        apply_rare_category_policy,
        audit_frames,
        RARE_CATEGORY_REVIEW_STATUSES,
    )
    apply_transform_with_audit(
        df,
        "original_treatment",
        "rare_category_grouping",
        apply_rare_category_policy,
        audit_frames,
        RARE_CATEGORY_REVIEW_STATUSES,
    )

    object_cols = df.select_dtypes(include=["object"]).columns
    for col in object_cols:
        df[col] = df[col].apply(
            lambda x: re.sub(r"\r?\n", "\r\n", x) if isinstance(x, str) else x
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    write_policy_audit(audit_frames, audit_output_path)
    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--audit-output", type=Path, default=None)
    args = parser.parse_args()

    run(args.input, args.output, args.audit_output)
    print(f"wrote transformed output to {args.output}")


if __name__ == "__main__":
    main()
