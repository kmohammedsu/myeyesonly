from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_INPUT = Path("data/processed/6_feature_engineered.csv")
DEFAULT_OUTPUT = Path("data/processed/7_modeling.csv")

REQUIRED_INPUT_COLUMNS = [
    "ground_wire",
    "guy_marker_installation",
    "physical_damage",
    "woodpecker_damage",
    "reject",
    "crossarm_integrity",
    "pole_ground_integrity",
    "pole_top_integrity",
    "pole_age",
    "shell_rot_depth_in_clean",
    "shell_thickness_in_clean",
    "comment_decay_pocket_heart_rot",
    "comment_general_decay_rot",
    "comment_rotten_zero_shell_butt",
    "comment_shell_rot",
    "comment_pole_top_rot",
    "comment_shell_thickness_2_inches",
    "comment_physical_damage",
    "comment_fire_char_damage",
    "comment_lightning_damage",
    "comment_animal_wildlife_damage",
    "comment_boring_insect_damage",
    "comment_crossarm_issues",
    "comment_equipment_issues",
    "comment_guy_wire_issues",
    "comment_ground_wire_issues",
    "comment_service_comm_line_issues",
]

GROUND_WIRE_MAP = {
    "intact": 1,
    "missing_broken": 0,
}

GUY_MARKER_MAP = {
    "no": 0,
    "yes": 1,
    "0": 0,
    "1": 1,
    "many": 1,
}

BINARY_YES_NO_MAP = {
    "no": 0,
    "yes": 1,
}

REJECT_MAP = {
    "pass": 0,
    "reject": 1,
    "not_in_field": np.nan,
}

INTEGRITY_MAP = {
    "excellent": 4,
    "good": 3,
    "fair": 2,
    "poor": 1,
    "bad": 0,
}

POLE_INTEGRITY_MAP = {
    "excellent": 1,
    "good": 1,
    "poor": 0,
    "bad": 0,
}

COMMENT_METADATA_COLUMNS = {
    "comment_categories",
    "comment_categories_str",
    "comment_category_count",
}

ENGINEERED_MODEL_COLUMN_ORDER = [
    "horizontal_load",
    "fiber_strength_psi",
    "min_circumference_top_in",
    "groundline_distance_from_butt_ft",
    "min_circumference_6ft_butt_in",
    "circumference_6ft_deficit",
    "pole_age",
    "bending_moment_ftlb",
    "bending_capacity_ftlb",
    "diameter_in",
    "effective_diameter_in",
    "effective_circumference_in",
    "damaged_bending_capacity_ftlb",
    "capacity_ratio",
    "crossarm_numeric",
    "pole_ground_numeric",
    "pole_top_numeric",
    "pole_top_x_age",
    "age_x_shell_rot_depth",
    "age_x_shell_thickness",
    "shell_rot_depth_pct_of_groundline_diameter",
    "shell_thickness_pct_of_groundline_radius",
    "shell_less_than_2_in_flag",
    "shell_thickness_missing",
    "shell_rot_depth_missing",
    "comment_damage_count",
    "comment_decay_count",
    "comment_hardware_issue_count",
]


def _require_columns(df: pd.DataFrame, columns: list[str]) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise KeyError(f"modeling_features missing required columns: {', '.join(missing)}")


def _replace_values(series: pd.Series, mapping: dict) -> pd.Series:
    missing = object()

    def replace_one(value):
        if pd.isna(value):
            return value
        try:
            mapped = mapping.get(value, missing)
        except TypeError:
            mapped = missing
        if mapped is not missing:
            return mapped
        return mapping.get(str(value).strip(), value)

    return series.map(replace_one)


def _to_binary_indicator(series: pd.Series, column_name: str) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.astype("Int64")

    if pd.api.types.is_numeric_dtype(series):
        values = set(series.dropna().unique())
        if values.issubset({0, 1}):
            return series.astype("Int64")

    normalized = series.map(
        lambda value: str(value).strip().lower() if pd.notna(value) else pd.NA
    )
    valid_values = {"true", "false", "1", "0"}
    non_null_values = set(normalized.dropna().unique())
    if not non_null_values.issubset(valid_values):
        unexpected = ", ".join(sorted(str(value) for value in non_null_values - valid_values)[:5])
        raise ValueError(f"{column_name} is not a boolean-like comment indicator: {unexpected}")

    return normalized.map({"true": 1, "false": 0, "1": 1, "0": 0}).astype("Int64")


def _encode_comment_indicators(df: pd.DataFrame) -> pd.DataFrame:
    comment_indicator_columns = [
        column
        for column in df.columns
        if column.startswith("comment_") and column not in COMMENT_METADATA_COLUMNS
    ]
    for column in comment_indicator_columns:
        df[column] = _to_binary_indicator(df[column], column)
    return df


def _encode_modeling_fields(df: pd.DataFrame) -> pd.DataFrame:
    df["ground_wire"] = _replace_values(df["ground_wire"], GROUND_WIRE_MAP)
    df["guy_marker_installation"] = _replace_values(
        df["guy_marker_installation"],
        GUY_MARKER_MAP,
    )
    df["physical_damage"] = _replace_values(df["physical_damage"], BINARY_YES_NO_MAP)
    df["woodpecker_damage"] = _replace_values(df["woodpecker_damage"], BINARY_YES_NO_MAP)

    df["reject"] = _replace_values(df["reject"], REJECT_MAP)
    df = df.dropna(subset=["reject"]).copy()
    df["reject"] = df["reject"].astype("Int64")
    return df


def _add_modeling_interactions(df: pd.DataFrame) -> pd.DataFrame:
    df["crossarm_numeric"] = df["crossarm_integrity"].map(INTEGRITY_MAP)
    df["pole_ground_numeric"] = df["pole_ground_integrity"].map(INTEGRITY_MAP)
    df["pole_top_numeric"] = df["pole_top_integrity"].map(POLE_INTEGRITY_MAP)
    df["pole_top_x_age"] = df["pole_top_numeric"] * df["pole_age"]
    df["age_x_shell_rot_depth"] = df["pole_age"] * df["shell_rot_depth_in_clean"]
    df["age_x_shell_thickness"] = df["pole_age"] * df["shell_thickness_in_clean"]
    df["shell_less_than_2_in_flag"] = (df["shell_thickness_in_clean"] < 2).astype(int)
    df["shell_thickness_missing"] = df["shell_thickness_in_clean"].isna().astype(int)
    df["shell_rot_depth_missing"] = df["shell_rot_depth_in_clean"].isna().astype(int)
    return df


def _add_comment_count_summaries(df: pd.DataFrame) -> pd.DataFrame:
    damage_cols = [
        "comment_physical_damage",
        "comment_fire_char_damage",
        "comment_lightning_damage",
        "comment_animal_wildlife_damage",
        "comment_boring_insect_damage",
    ]

    df["comment_damage_count"] = df[damage_cols].sum(axis=1)

    decay_cols = [
        "comment_decay_pocket_heart_rot",
        "comment_general_decay_rot",
        "comment_rotten_zero_shell_butt",
        "comment_shell_rot",
        "comment_pole_top_rot",
        "comment_shell_thickness_2_inches",
    ]

    df["comment_decay_count"] = df[decay_cols].sum(axis=1)

    hardware_cols = [
        "comment_crossarm_issues",
        "comment_equipment_issues",
        "comment_guy_wire_issues",
        "comment_ground_wire_issues",
        "comment_service_comm_line_issues",
    ]

    df["comment_hardware_issue_count"] = df[hardware_cols].sum(axis=1)
    return df


def _order_modeling_columns(df: pd.DataFrame) -> pd.DataFrame:
    engineered = [column for column in ENGINEERED_MODEL_COLUMN_ORDER if column in df.columns]
    engineered_set = set(engineered)
    base_columns = [
        column
        for column in df.columns
        if column not in engineered_set and column != "construction_year_of_pole"
    ]
    remainder = [
        column
        for column in df.columns
        if column not in set(base_columns)
        and column not in engineered_set
        and column != "construction_year_of_pole"
    ]
    return df[base_columns + engineered + remainder]


def build_modeling_features(df: pd.DataFrame) -> pd.DataFrame:
    _require_columns(df, REQUIRED_INPUT_COLUMNS)
    out = df.copy()
    out = _encode_modeling_fields(out)
    out = _encode_comment_indicators(out)
    out = _add_modeling_interactions(out)
    out = _add_comment_count_summaries(out)
    return _order_modeling_columns(out)


def run(input_path: Path = DEFAULT_INPUT, output_path: Path = DEFAULT_OUTPUT) -> pd.DataFrame:
    df = pd.read_csv(input_path, low_memory=False, float_precision="round_trip")
    result = build_modeling_features(df)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create model-ready features from the engineered pole inspection dataset."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    result = run(args.input, args.output)
    print(f"wrote modeling dataset with {len(result):,} rows to {args.output}")


if __name__ == "__main__":
    main()
