from __future__ import annotations

import unittest
import shutil
from pathlib import Path

import pandas as pd

from src.pole_inspection.pipeline.clean_standardize import (
    apply_configured_binary_policy,
    apply_configured_categorical_map,
    apply_configured_numeric_policy,
    apply_configured_row_filters,
    normalize_circuit,
    run,
)

TEST_ARTIFACT_DIR = Path(__file__).resolve().parent / "_artifacts" / "preprocess_clean_standardize"


class PreprocessCleanStandardizeTest(unittest.TestCase):
    def test_numeric_policy_cleans_groundline_circumference(self) -> None:
        result = apply_configured_numeric_policy(
            pd.Series(["1978", "4935", "409", "37"]),
            "groundline_circumference_in",
        )

        self.assertEqual(result.iloc[0], 37)
        self.assertEqual(result.iloc[1], 49)
        self.assertTrue(pd.isna(result.iloc[2]))
        self.assertEqual(result.iloc[3], 37)

    def test_binary_policy_standardizes_stage_one_reject_values(self) -> None:
        result = apply_configured_binary_policy(
            pd.Series(["reject", "pass", "0t_in_field", "not_in_field"]),
            "reject",
        )

        self.assertEqual(result.tolist(), ["yes", "no", "not_in_field", "not_in_field"])

    def test_circuit_name_uses_mapping_csv_after_normalization(self) -> None:
        series = pd.Series(
            [
                "southwest - orchard -> bridgeport to sunset",
                "bridgeport-1",
                None,
            ]
        )

        result = apply_configured_categorical_map(
            series.apply(normalize_circuit),
            "circuit_name",
        )

        self.assertEqual(result.iloc[0], "southwest orchard")
        self.assertEqual(result.iloc[1], "bridgeport-1")
        self.assertTrue(pd.isna(result.iloc[2]))

    def test_manufacturer_map_title_cases_passthrough_values(self) -> None:
        result = apply_configured_categorical_map(
            pd.Series(["oeser cedar co.", "custom vendor"]),
            "manufacturer",
        )

        self.assertEqual(result.tolist(), ["Oeser Inc.", "Custom Vendor"])

    def test_configured_row_filters_drop_known_field_exclusions(self) -> None:
        df = pd.DataFrame(
            {
                "install_pole_number": ["4", "0", "0", "0", "0", "0"],
                "comments": [
                    "clean pole",
                    "not in field",
                    "no access",
                    "no access",
                    "no pole",
                    "normal inspection",
                ],
                "reject": ["no", "no", "no", "yes", "no", "no"],
            }
        )

        result = apply_configured_row_filters(df)

        self.assertEqual(result["comments"].tolist(), ["no access", "normal inspection"])
        self.assertEqual(result["reject"].tolist(), ["yes", "no"])

    def test_run_writes_audit_for_silent_exclusions_and_nulling(self) -> None:
        shutil.rmtree(TEST_ARTIFACT_DIR, ignore_errors=True)
        TEST_ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
        input_path = TEST_ARTIFACT_DIR / "input.csv"
        output_path = TEST_ARTIFACT_DIR / "clean.csv"
        audit_path = TEST_ARTIFACT_DIR / "clean_audit.csv"

        pd.DataFrame(
            {
                "source_file": ["a.xlsx", "b.xlsx"],
                "source_sheet": ["Sheet1", "Sheet1"],
                "year": [2024, 2024],
                "estimated_remaining_strength_groundline": ["80", "80"],
                "groundline_circumference_in": ["16", "40"],
                "pole_not_inspected": ["no", "no"],
                "reject": ["no", "no"],
                "shell_thickness_in": ["bad", "3"],
                "shell_rot_depth_in": ["bad", "1"],
                "circuit_name": ["demo", "demo"],
                "install_pole_number": ["0a", "4"],
                "comments": ["clean pole", "normal inspection"],
                "x_coordinates": ["not-a-coordinate", "-122.4"],
                "y_coordinates": ["47.2", "47.2"],
            }
        ).to_csv(input_path, index=False)

        result = run(input_path, output_path, audit_path)
        audit = pd.read_csv(audit_path)

        self.assertEqual(len(result), 1)
        issue_types = set(audit["issue_type"])
        self.assertIn("row_excluded_install_pole_number", issue_types)
        self.assertIn("invalid_shell_thickness_to_null", issue_types)
        self.assertIn("invalid_shell_rot_depth_to_null", issue_types)
        self.assertIn("groundline_circumference_below_min_to_null", issue_types)
        self.assertIn("invalid_coordinates_to_null", issue_types)

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(TEST_ARTIFACT_DIR, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
