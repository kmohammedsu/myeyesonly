from __future__ import annotations

import shutil
import unittest
from pathlib import Path

import pandas as pd

from src.pole_inspection.modeling import (
    feature_engineering,
    feature_schema as modeling_features,
)


TEST_ARTIFACT_DIR = Path(__file__).resolve().parent / "_artifacts" / "modeling_features"


def _sample_input() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "source_file": ["demo.xlsx", "demo.xlsx"],
            "source_sheet": ["Sheet1", "Sheet1"],
            "year": [2024, 2024],
            "construction_year_of_pole": [2000, 2005],
            "ground_wire": ["intact", "missing_broken"],
            "groundline_circumference_in": [40.0, 38.0],
            "guy_marker_installation": ["yes", "no"],
            "physical_damage": ["yes", "no"],
            "pole_class": ["1", "2"],
            "pole_length_ft": [55, 50],
            "crossarm_integrity": ["good", "poor"],
            "pole_ground_integrity": ["fair", "bad"],
            "pole_top_integrity": ["good", "poor"],
            "reject": ["pass", "not_in_field"],
            "shell_rot_depth_in_clean": [2.0, 0.0],
            "shell_thickness_in_clean": [4.0, 1.5],
            "species": ["Douglas Fir", "Western Red Cedar"],
            "woodpecker_damage": ["no", "yes"],
            "comment_physical_damage": [True, False],
            "comment_fire_char_damage": [False, False],
            "comment_lightning_damage": [True, False],
            "comment_animal_wildlife_damage": [False, True],
            "comment_boring_insect_damage": [False, True],
            "comment_decay_pocket_heart_rot": [True, False],
            "comment_general_decay_rot": [False, True],
            "comment_rotten_zero_shell_butt": [False, False],
            "comment_shell_rot": [True, False],
            "comment_pole_top_rot": [False, True],
            "comment_shell_thickness_2_inches": [True, False],
            "comment_crossarm_issues": [True, False],
            "comment_equipment_issues": [False, True],
            "comment_guy_wire_issues": [True, False],
            "comment_ground_wire_issues": [False, True],
            "comment_service_comm_line_issues": [False, False],
        }
    )


class ModelingFeaturesTest(unittest.TestCase):
    def test_build_modeling_features_encodes_and_filters_target(self) -> None:
        engineered = feature_engineering.build_features(_sample_input())
        result = modeling_features.build_modeling_features(engineered)

        self.assertEqual(len(result), 1)
        self.assertEqual(result.loc[0, "reject"], 0)
        self.assertEqual(result.loc[0, "ground_wire"], 1)
        self.assertEqual(result.loc[0, "guy_marker_installation"], 1)
        self.assertEqual(result.loc[0, "physical_damage"], 1)
        self.assertEqual(result.loc[0, "woodpecker_damage"], 0)
        self.assertEqual(result.loc[0, "crossarm_numeric"], 3)
        self.assertEqual(result.loc[0, "pole_ground_numeric"], 2)
        self.assertEqual(result.loc[0, "pole_top_numeric"], 1)
        self.assertEqual(result.loc[0, "pole_top_x_age"], 24)
        self.assertEqual(result.loc[0, "age_x_shell_rot_depth"], 48)
        self.assertEqual(result.loc[0, "age_x_shell_thickness"], 96)
        self.assertEqual(result.loc[0, "shell_less_than_2_in_flag"], 0)
        self.assertEqual(result.loc[0, "shell_thickness_missing"], 0)
        self.assertEqual(result.loc[0, "shell_rot_depth_missing"], 0)
        self.assertEqual(result.loc[0, "comment_damage_count"], 2)
        self.assertEqual(result.loc[0, "comment_decay_count"], 3)
        self.assertEqual(result.loc[0, "comment_hardware_issue_count"], 2)
        self.assertEqual(result.loc[0, "comment_shell_rot"], 1)
        self.assertEqual(result.loc[0, "comment_equipment_issues"], 0)
        self.assertEqual(str(result["comment_shell_rot"].dtype), "Int64")
        self.assertEqual(str(result["comment_equipment_issues"].dtype), "Int64")
        self.assertNotIn("construction_year_of_pole", result.columns)
        self.assertLess(
            result.columns.get_loc("capacity_ratio"),
            result.columns.get_loc("crossarm_numeric"),
        )
        self.assertLess(
            result.columns.get_loc("age_x_shell_thickness"),
            result.columns.get_loc("shell_rot_depth_pct_of_groundline_diameter"),
        )
        self.assertLess(
            result.columns.get_loc("shell_rot_depth_missing"),
            result.columns.get_loc("comment_damage_count"),
        )

    def test_run_writes_modeling_output(self) -> None:
        shutil.rmtree(TEST_ARTIFACT_DIR, ignore_errors=True)
        TEST_ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
        input_path = TEST_ARTIFACT_DIR / "features.csv"
        output_path = TEST_ARTIFACT_DIR / "7_modeling.csv"
        feature_engineering.build_features(_sample_input()).to_csv(input_path, index=False)

        result = modeling_features.run(input_path, output_path)

        self.assertEqual(len(result), 1)
        self.assertTrue(output_path.exists())

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(TEST_ARTIFACT_DIR, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
