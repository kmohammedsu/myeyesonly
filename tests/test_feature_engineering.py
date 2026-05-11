from __future__ import annotations

import shutil
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.pole_inspection.modeling import feature_engineering


TEST_ARTIFACT_DIR = Path(__file__).resolve().parent / "_artifacts" / "feature_engineering"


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
            "comment_physical_damage": [1, 0],
            "comment_fire_char_damage": [0, 0],
            "comment_lightning_damage": [1, 0],
            "comment_animal_wildlife_damage": [0, 1],
            "comment_boring_insect_damage": [0, 1],
        }
    )


class FeatureEngineeringTest(unittest.TestCase):
    def test_build_features_creates_domain_features_without_model_encoding(self) -> None:
        result = feature_engineering.build_features(_sample_input())

        self.assertEqual(len(result), 2)
        self.assertEqual(result.loc[0, "reject"], "pass")
        self.assertEqual(result.loc[0, "horizontal_load"], 4500)
        self.assertEqual(result.loc[0, "fiber_strength_psi"], 8000)
        self.assertEqual(result.loc[0, "pole_age"], 24)
        self.assertEqual(result.loc[0, "ground_wire"], "intact")
        self.assertEqual(result.loc[0, "physical_damage"], "yes")
        self.assertAlmostEqual(
            result.loc[0, "effective_diameter_in"],
            (40.0 / np.pi) - 2.0,
        )
        self.assertIn("capacity_ratio", result.columns)
        self.assertIn("construction_year_of_pole", result.columns)
        self.assertNotIn("crossarm_numeric", result.columns)
        self.assertNotIn("comment_damage_count", result.columns)

    def test_run_writes_feature_output(self) -> None:
        shutil.rmtree(TEST_ARTIFACT_DIR, ignore_errors=True)
        TEST_ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
        input_path = TEST_ARTIFACT_DIR / "stage5.csv"
        output_path = TEST_ARTIFACT_DIR / "features.csv"
        _sample_input().to_csv(input_path, index=False)

        result = feature_engineering.run(input_path, output_path)

        self.assertEqual(len(result), 2)
        self.assertTrue(output_path.exists())

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(TEST_ARTIFACT_DIR, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
