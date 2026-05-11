from __future__ import annotations

import json
import re
import unittest
from pathlib import Path

import pandas as pd

from src.pole_inspection.modeling import train as modeling
from src.pole_inspection.utils.policy_helpers import load_policies


ROOT = Path(__file__).resolve().parents[1]
CONFIG_ROOT = ROOT / "src" / "pole_inspection"
CONFIG_DIR = CONFIG_ROOT / "config"
POLICIES_PATH = CONFIG_DIR / "policies.json"


class ConfigLintTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.policy_index = json.loads(POLICIES_PATH.read_text(encoding="utf-8"))
        cls.policies = load_policies(CONFIG_DIR)

    def test_policy_include_files_exist(self) -> None:
        self.assertIn("include_files", self.policy_index)

        for file_name in self.policy_index["include_files"]:
            with self.subTest(file_name=file_name):
                self.assertTrue((CONFIG_DIR / file_name).exists())

    def test_categorical_mapping_files_exist_with_required_columns(self) -> None:
        for column_name, policy in self.policies["categorical_maps"].items():
            with self.subTest(column_name=column_name):
                mapping_path = CONFIG_ROOT / policy["mapping_file"]
                self.assertTrue(mapping_path.exists(), f"Missing mapping file: {mapping_path}")

                mapping_df = pd.read_csv(mapping_path)
                self.assertIn("raw_value", mapping_df.columns)
                self.assertIn("canonical_value", mapping_df.columns)

    def test_extraction_alias_config_has_expected_shape(self) -> None:
        extraction_config = self.policies["extraction"]
        aliases = extraction_config["column_aliases"]

        self.assertIsInstance(aliases, dict)
        self.assertIn("comments", aliases)
        self.assertIn("comments 2", aliases)
        self.assertIn("groundline circumference (in)", aliases)
        self.assertGreater(sum(len(values) for values in aliases.values()), len(aliases))
        self.assertTrue(extraction_config["safe_column_names"])
        self.assertTrue(extraction_config["normalize_values"])

    def test_policy_column_keys_are_snake_case(self) -> None:
        sections = [
            self.policies["categorical_maps"],
            self.policies["binary_fields"],
            self.policies["numeric_fields"],
            self.policies["rare_category_grouping"],
            self.policies["thresholds"].get("column_overrides", {}),
            self.policies["value_transform"]["simple_replacements"],
            self.policies["value_transform"]["binary_fields"],
            self.policies["value_transform"]["numeric_fields"],
            self.policies["value_transform"]["custom_transforms"],
        ]
        for stage_policy in self.policies["stage_validations"].values():
            sections.append(stage_policy.get("null_rate_max", {}))
            sections.append(stage_policy.get("allowed_values", {}))

        for section in sections:
            for column_name in section:
                with self.subTest(column_name=column_name):
                    self.assertRegex(column_name, r"^[a-z][a-z0-9_]*$")

    def test_numeric_field_policies_have_replacements(self) -> None:
        numeric_sections = [
            self.policies["numeric_fields"],
            self.policies["value_transform"]["numeric_fields"],
        ]

        for section in numeric_sections:
            for column_name, policy in section.items():
                with self.subTest(column_name=column_name):
                    self.assertIn("replacements", policy)
                    self.assertIsInstance(policy["replacements"], dict)

    def test_binary_field_policies_have_truthy_and_falsy_values(self) -> None:
        binary_sections = [
            self.policies["binary_fields"],
            self.policies["value_transform"]["binary_fields"],
        ]

        for section in binary_sections:
            for column_name, policy in section.items():
                with self.subTest(column_name=column_name):
                    self.assertIn("truthy", policy)
                    self.assertIn("falsy", policy)
                    self.assertIsInstance(policy["truthy"], list)
                    self.assertIsInstance(policy["falsy"], list)

    def test_rare_category_policies_have_thresholds(self) -> None:
        for column_name, policy in self.policies["rare_category_grouping"].items():
            with self.subTest(column_name=column_name):
                self.assertIn("threshold", policy)
                self.assertGreater(policy["threshold"], 0)

    def test_custom_transform_policies_have_expected_keys(self) -> None:
        custom = self.policies["value_transform"]["custom_transforms"]

        self.assertIn("null_values", custom["pole_length_ft"])
        self.assertIn("round_to", custom["pole_length_ft"])
        self.assertIn("pre_replacements", custom["guy_marker_installation"])
        self.assertIn("collapse_to", custom["guy_marker_installation"])
        self.assertIn("final_replacements", custom["guy_marker_installation"])

    def test_stage_validation_policies_have_supported_check_groups(self) -> None:
        supported_groups = {"null_rate_max", "allowed_values"}

        for stage_name, policy in self.policies["stage_validations"].items():
            with self.subTest(stage_name=stage_name):
                self.assertTrue(set(policy).issubset(supported_groups))

    def test_stage_one_config_has_row_filters_and_pole_class_map(self) -> None:
        row_filters = self.policies["row_filters"]
        pole_class_map = self.policies["pole_class_map"]

        self.assertIn("install_pole_number_exclude", row_filters)
        self.assertIn("comment_contains_exclude", row_filters)
        self.assertIn("conditional_comment_excludes", row_filters)
        self.assertEqual(pole_class_map["h1"], "H1")
        self.assertIsNone(pole_class_map["0"])

    def test_comment_category_config_has_valid_shapes(self) -> None:
        config = self.policies["comment_categories"]
        category_dict = config["category_dict"]
        regex_patterns = config["regex_patterns"]
        thin_shell = config["thin_shell"]

        self.assertIsInstance(category_dict, dict)
        self.assertGreater(len(category_dict), 0)
        self.assertIsInstance(regex_patterns, list)
        self.assertGreater(len(regex_patterns), 0)
        self.assertIn("feature_name", thin_shell)
        self.assertIn("threshold_inches", thin_shell)

        for category, phrases in category_dict.items():
            with self.subTest(category=category):
                self.assertEqual(category, category.lower())
                self.assertNotIn(" ", category)
                self.assertIsInstance(phrases, list)
                self.assertGreater(len(phrases), 0)

        for item in regex_patterns:
            with self.subTest(pattern=item["pattern"]):
                self.assertIn("pattern", item)
                self.assertIn("category", item)
                re.compile(item["pattern"])
                self.assertEqual(item["category"], item["category"].lower())
                self.assertNotIn(" ", item["category"])

    def test_feature_engineering_config_has_domain_mappings(self) -> None:
        config = self.policies["feature_engineering"]

        self.assertIn("pole_class_to_load", config)
        self.assertIn("species_to_fiber_strength", config)
        self.assertGreater(len(config["pole_class_to_load"]), 0)
        self.assertGreater(len(config["species_to_fiber_strength"]), 0)
        self.assertEqual(config["pole_class_to_load"]["1"], 4500)
        self.assertEqual(config["species_to_fiber_strength"]["Douglas Fir"], 8000)

    def test_modeling_feature_schema_has_valid_feature_sets(self) -> None:
        schema = self.policies["modeling_feature_schema"]

        self.assertEqual(schema["target"], "reject")
        self.assertIn(schema["active_feature_set"], schema["feature_sets"])
        self.assertIsInstance(schema["id_columns"], list)
        self.assertIsInstance(schema["always_exclude"], list)

        for feature_set_name in schema["feature_sets"]:
            with self.subTest(feature_set_name=feature_set_name):
                spec = modeling.resolve_feature_set(schema, feature_set_name)
                self.assertGreater(len(spec["selected_features"]), 0)
                self.assertEqual(
                    len(spec["selected_features"]),
                    len(set(spec["selected_features"])),
                )
                self.assertNotIn(schema["target"], spec["selected_features"])
                for column_name in spec["selected_features"]:
                    self.assertRegex(column_name, r"^[a-z][a-z0-9_]*$")

    def test_model_training_defaults_have_threshold_and_xgboost_params(self) -> None:
        defaults = self.policies["model_training_defaults"]

        self.assertIn("threshold", defaults)
        self.assertGreater(defaults["threshold"], 0)
        self.assertLess(defaults["threshold"], 1)
        self.assertIn("xgboost_params", defaults)
        self.assertEqual(defaults["threshold"], modeling.DEFAULT_THRESHOLD)
        self.assertEqual(
            defaults["xgboost_params"]["n_estimators"],
            modeling.DEFAULT_XGB_PARAMS["n_estimators"],
        )
        self.assertIn("scale_pos_weight", defaults["xgboost_params"])


if __name__ == "__main__":
    unittest.main()
