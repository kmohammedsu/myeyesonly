from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.pole_inspection.reference.ansi_table_species_lookup import (
    groundline_distance,
    min_circ_6ft_df,
    min_circ_6ft_erc,
    min_circ_6ft_larch,
    min_circ_6ft_pf,
    min_circ_6ft_wrc,
    min_circ_top,
)
from src.pole_inspection.utils.policy_helpers import load_policies


DEFAULT_INPUT = Path("data/processed/5_shell_thickness.csv")
DEFAULT_OUTPUT = Path("data/processed/6_feature_engineered.csv")
FEATURE_ENGINEERING_POLICIES = load_policies().get("feature_engineering", {})

REQUIRED_INPUT_COLUMNS = [
    "construction_year_of_pole",
    "groundline_circumference_in",
    "pole_class",
    "pole_length_ft",
    "shell_rot_depth_in_clean",
    "shell_thickness_in_clean",
    "species",
    "year",
]

POLE_CLASS_TO_LOAD = FEATURE_ENGINEERING_POLICIES["pole_class_to_load"]
SPECIES_TO_FIBER_STRENGTH = FEATURE_ENGINEERING_POLICIES["species_to_fiber_strength"]

SPECIES_CIRCUMFERENCE_LOOKUPS = [
    ({"Douglas Fir", "Southern Pine"}, min_circ_6ft_df),
    ({"Western Red Cedar", "Ponderosa Pine"}, min_circ_6ft_wrc),
    ({"Western Larch"}, min_circ_6ft_larch),
    ({"Western Fir", "Red Pine"}, min_circ_6ft_pf),
    ({"Eastern Red Cedar"}, min_circ_6ft_erc),
]

BENDING_CAPACITY_K = 0.000264


def _require_columns(df: pd.DataFrame, columns: list[str]) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise KeyError(f"feature_engineering missing required columns: {', '.join(missing)}")


def _map_minimum_circumference(df: pd.DataFrame) -> None:
    df["min_circumference_top_in"] = df["pole_class"].map(min_circ_top)
    df["groundline_distance_from_butt_ft"] = df["pole_length_ft"].map(groundline_distance)
    df["min_circumference_6ft_butt_in"] = np.nan

    for species_values, circumference_lookup in SPECIES_CIRCUMFERENCE_LOOKUPS:
        mask = df["species"].isin(species_values)
        df.loc[mask, "min_circumference_6ft_butt_in"] = [
            circumference_lookup.get(key, np.nan)
            for key in zip(df.loc[mask, "pole_length_ft"], df.loc[mask, "pole_class"])
        ]


def _add_reference_features(df: pd.DataFrame) -> pd.DataFrame:
    df["horizontal_load"] = df["pole_class"].map(POLE_CLASS_TO_LOAD).astype("Int64")
    df["fiber_strength_psi"] = df["species"].map(SPECIES_TO_FIBER_STRENGTH).astype("Int64")
    _map_minimum_circumference(df)

    df["circumference_6ft_deficit"] = (
        df["groundline_circumference_in"] - df["min_circumference_6ft_butt_in"]
    )
    df["pole_age"] = df["year"] - df["construction_year_of_pole"]
    return df


def _add_strength_capacity_features(df: pd.DataFrame) -> pd.DataFrame:
    df["bending_moment_ftlb"] = (
        (df["pole_length_ft"] - 2 - df["pole_length_ft"].map(groundline_distance))
        * df["horizontal_load"]
    )
    df["bending_capacity_ftlb"] = (
        BENDING_CAPACITY_K
        * df["fiber_strength_psi"]
        * df["groundline_circumference_in"] ** 3
    )

    df["diameter_in"] = df["groundline_circumference_in"] / np.pi
    df["effective_diameter_in"] = df["diameter_in"] - df["shell_rot_depth_in_clean"]
    df["effective_circumference_in"] = np.pi * df["effective_diameter_in"]
    df["damaged_bending_capacity_ftlb"] = (
        BENDING_CAPACITY_K
        * df["fiber_strength_psi"]
        * df["effective_circumference_in"] ** 3
    )
    df["capacity_ratio"] = (
        df["damaged_bending_capacity_ftlb"] / df["bending_capacity_ftlb"]
    )

    C = df["groundline_circumference_in"]
    D = C / np.pi
    R = C / (2 * np.pi)
    df["shell_rot_depth_pct_of_groundline_diameter"] = (
        df["shell_rot_depth_in_clean"] / D
    )

    df["shell_thickness_pct_of_groundline_radius"] = (
        df["shell_thickness_in_clean"] / R
    )

    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    _require_columns(df, REQUIRED_INPUT_COLUMNS)
    out = df.copy()
    out = _add_reference_features(out)
    out = _add_strength_capacity_features(out)
    return out


def run(input_path: Path = DEFAULT_INPUT, output_path: Path = DEFAULT_OUTPUT) -> pd.DataFrame:
    df = pd.read_csv(input_path, low_memory=False)
    result = build_features(df)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create reusable features from the standardized pole inspection dataset."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    result = run(args.input, args.output)
    print(f"wrote feature dataset with {len(result):,} rows to {args.output}")


if __name__ == "__main__":
    main()
