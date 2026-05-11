from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

import src.pole_inspection.pipeline.clean_standardize as current_rules

from src.pole_inspection.utils.policy_helpers import CONFIG_DIR, strip_dot_zero


DEFAULT_INPUT = Path("data/processed/1_extracted_normalized.csv")
DEFAULT_MAPPING_DIR = CONFIG_DIR / "mappings"


def _load_input(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    return df.dropna(axis=1, how="all").dropna(axis=0, how="all").drop_duplicates()


def _normalize_series(series: pd.Series) -> pd.Series:
    series = series.astype(str).str.lower().str.strip().map(strip_dot_zero)
    return series.map(lambda x: np.nan if x == "nan" else x)


def _build_pairs(raw_series: pd.Series, canonical_series: pd.Series) -> pd.DataFrame:
    pairs = pd.DataFrame(
        {
            "raw_value": raw_series,
            "canonical_value": canonical_series,
        }
    ).dropna()
    pairs["raw_value"] = pairs["raw_value"].astype(str).str.strip()
    pairs["canonical_value"] = pairs["canonical_value"].astype(str).str.strip()
    pairs = pairs.drop_duplicates().sort_values(["canonical_value", "raw_value"])
    return pairs.reset_index(drop=True)


def _seed_circuit_map(df: pd.DataFrame) -> pd.DataFrame:
    raw = _normalize_series(df["circuit name"])
    canonical = current_rules.apply_configured_categorical_map(
        raw.apply(current_rules.normalize_circuit),
        "circuit_name",
    )
    return _build_pairs(raw, canonical)


def _seed_species_map(df: pd.DataFrame) -> pd.DataFrame:
    raw = _normalize_series(df["species"])
    canonical = current_rules.apply_configured_categorical_map(raw, "species")
    return _build_pairs(raw, canonical)


def _seed_pole_top_map(df: pd.DataFrame) -> pd.DataFrame:
    raw = _normalize_series(df["pole top integrity"])
    canonical = current_rules.apply_configured_categorical_map(raw, "pole_top_integrity")
    return _build_pairs(raw, canonical)


def _seed_manufacturer_map(df: pd.DataFrame) -> pd.DataFrame:
    raw = _normalize_series(df["manufacturer"])
    canonical = current_rules.apply_configured_categorical_map(raw, "manufacturer")
    return _build_pairs(raw, canonical)


def _seed_original_treatment_map(df: pd.DataFrame) -> pd.DataFrame:
    raw = _normalize_series(df["original treatment"])
    canonical = current_rules.apply_configured_categorical_map(raw, "original_treatment")
    return _build_pairs(raw, canonical)


SEEDERS = {
    "circuit_name.csv": _seed_circuit_map,
    "species.csv": _seed_species_map,
    "pole_top_integrity.csv": _seed_pole_top_map,
    "manufacturer.csv": _seed_manufacturer_map,
    "original_treatment.csv": _seed_original_treatment_map,
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--mapping-dir", type=Path, default=DEFAULT_MAPPING_DIR)
    args = parser.parse_args()

    df = _load_input(args.input)
    args.mapping_dir.mkdir(parents=True, exist_ok=True)

    for filename, seeder in SEEDERS.items():
        mapping_df = seeder(df)
        output_path = args.mapping_dir / filename
        mapping_df.to_csv(output_path, index=False)
        print(f"seeded {filename}: {len(mapping_df)} rows")


if __name__ == "__main__":
    main()
