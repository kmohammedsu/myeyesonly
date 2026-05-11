from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path
import json
import shutil
from unittest import mock

import numpy as np
import pandas as pd

from src.pole_inspection.modeling import train as modeling


TEST_ARTIFACT_DIR = Path(__file__).resolve().parent / "_artifacts" / "modeling"


class ModelingFeatureSchemaTest(unittest.TestCase):
    def test_resolve_active_feature_set_groups_columns_by_modeling_type(self) -> None:
        spec = modeling.resolve_feature_set()

        self.assertEqual(spec["feature_set_name"], "baseline")
        self.assertEqual(spec["target"], "reject")
        self.assertIn("capacity_ratio", spec["feature_groups"]["numeric"])
        self.assertIn("pole_top_numeric", spec["feature_groups"]["binary"])
        self.assertIn("shell_rot_depth_missing", spec["feature_groups"]["binary"])
        self.assertIn("comment_hardware_issue_count", spec["feature_groups"]["count"])
        self.assertIn("species", spec["feature_groups"]["categorical"])
        self.assertNotIn("year", spec["selected_features"])
        self.assertNotIn("reject", spec["selected_features"])
        self.assertNotIn("source_file", spec["selected_features"])
        self.assertNotIn("equipment", spec["selected_features"])
        self.assertNotIn("comments", spec["selected_features"])

    def test_resolve_feature_set_rejects_unknown_names(self) -> None:
        with self.assertRaisesRegex(KeyError, "Unknown modeling feature set"):
            modeling.resolve_feature_set(feature_set_name="domain_only")

    def test_always_exclude_overrides_feature_group_membership(self) -> None:
        schema = {
            "target": "reject",
            "id_columns": ["source_file"],
            "always_exclude": ["comment_shell_rot"],
            "active_feature_set": "demo",
            "feature_sets": {
                "demo": {
                    "binary": ["comment_shell_rot", "shell_rot_depth_missing"],
                }
            },
        }

        spec = modeling.resolve_feature_set(schema=schema)

        self.assertNotIn("comment_shell_rot", spec["selected_features"])
        self.assertIn("shell_rot_depth_missing", spec["selected_features"])

    def test_select_modeling_xy_returns_configured_features_and_target(self) -> None:
        spec = modeling.resolve_feature_set()
        df = pd.DataFrame(
            {
                column: [1]
                for column in [spec["target"], *spec["selected_features"]]
            }
        )

        X, y, selected_spec = modeling.select_modeling_xy(
            df,
            feature_set_name="baseline",
        )

        self.assertEqual(selected_spec["feature_set_name"], "baseline")
        self.assertEqual(list(X.columns), spec["selected_features"])
        self.assertEqual(y.name, "reject")

    def test_select_modeling_xy_raises_for_missing_selected_feature(self) -> None:
        df = pd.DataFrame({"reject": [0], "capacity_ratio": [0.8]})

        with self.assertRaisesRegex(KeyError, "missing selected columns"):
            modeling.select_modeling_xy(df, feature_set_name="baseline")

    def test_prepare_model_matrix_keeps_pole_class_as_ordered_numeric_feature(self) -> None:
        feature_spec = {
            "selected_features": ["pole_class", "capacity_ratio", "species"],
            "feature_groups": {
                "numeric": ["capacity_ratio"],
                "ordinal": ["pole_class"],
                "binary": [],
                "count": [],
                "categorical": ["species"],
            },
        }
        X = pd.DataFrame(
            {
                "pole_class": ["6", "H6"],
                "capacity_ratio": [0.5, 0.9],
                "species": ["Douglas Fir", "Western Red Cedar"],
            }
        )

        result = modeling.prepare_model_matrix(X, feature_spec)

        self.assertIn("pole_class", result.columns)
        self.assertGreater(result.loc[1, "pole_class"], result.loc[0, "pole_class"])
        self.assertIn("species_Douglas Fir", result.columns)
        self.assertIn("species_Western Red Cedar", result.columns)

    def test_make_time_split_infers_latest_test_and_previous_validation(self) -> None:
        df = pd.DataFrame({"year": [2023, 2023, 2024, 2025, 2025]})

        split_labels, split_info = modeling.make_time_split(df)

        self.assertEqual(split_info["validation_year"], 2024)
        self.assertEqual(split_info["test_year"], 2025)
        self.assertEqual(split_labels.tolist(), ["train", "train", "validation", "test", "test"])

    def test_make_time_split_uses_explicit_start_years(self) -> None:
        df = pd.DataFrame({"year": [2021, 2022, 2023, 2024, 2025]})

        split_labels, split_info = modeling.make_time_split(
            df,
            validation_year=2023,
            test_year=2025,
        )

        self.assertEqual(split_info["row_counts"], {"train": 2, "validation": 2, "test": 1})
        self.assertEqual(split_labels.tolist(), ["train", "train", "validation", "validation", "test"])

    def test_compute_rejected_shap_drivers_exports_protective_outputs(self) -> None:
        X_model = pd.DataFrame(
            {
                "feature_a": [10.0, 20.0],
                "feature_b": [1.0, 2.0],
                "feature_c": [5.0, 6.0],
                "feature_d": [7.0, 8.0],
            },
            index=[101, 202],
        )
        predictions = pd.Series([0.9, 0.8], index=X_model.index)
        metadata = pd.DataFrame({"equipment": ["eq-1", "eq-2"]}, index=X_model.index)
        shap_values = np.array(
            [
                [0.8, 0.3, -0.5, -0.2],
                [0.4, 0.1, -0.7, -0.6],
            ]
        )

        class _FakeTreeExplainer:
            def __init__(self, model) -> None:
                self.model = model

            def shap_values(self, X) -> np.ndarray:
                return shap_values

        fake_shap = types.SimpleNamespace(TreeExplainer=_FakeTreeExplainer)

        with mock.patch.dict(sys.modules, {"shap": fake_shap}):
            (
                rejected_drivers,
                shap_importance,
                protective_drivers,
                protective_importance,
            ) = modeling._compute_rejected_shap_drivers(
                object(),
                X_model,
                predictions,
                metadata,
                top_n=2,
            )

        self.assertEqual(rejected_drivers.loc[0, "feature_1"], "feature_a")
        self.assertEqual(rejected_drivers.loc[0, "feature_2"], "feature_b")
        self.assertEqual(protective_drivers.loc[0, "feature_1"], "feature_c")
        self.assertEqual(protective_drivers.loc[0, "feature_2"], "feature_d")
        self.assertAlmostEqual(protective_drivers.loc[1, "feature_1_shap"], -0.7)
        self.assertAlmostEqual(protective_drivers.loc[1, "feature_2_shap"], -0.6)
        self.assertEqual(protective_importance.iloc[0]["feature"], "feature_c")
        self.assertAlmostEqual(protective_importance.iloc[0]["mean_negative_shap_rejected"], -0.6)
        self.assertEqual(shap_importance.iloc[0]["feature"], "feature_a")


class ModelingCliTest(unittest.TestCase):
    def tearDown(self) -> None:
        shutil.rmtree(TEST_ARTIFACT_DIR, ignore_errors=True)

    def test_run_baseline_model_writes_manifest_and_metrics_provenance(self) -> None:
        df = pd.DataFrame(
            {
                "pole": ["P-1", "P-2", "P-3", "P-4"],
                "year": [2021, 2022, 2023, 2024],
            }
        )
        X_raw = pd.DataFrame({"feature_a": [0.1, 0.9, 0.8, 0.2]}, index=df.index)
        y_raw = pd.Series([0, 1, 1, 0], index=df.index, name="reject")
        feature_spec = {
            "feature_set_name": "baseline",
            "target": "reject",
            "id_columns": [],
            "feature_groups": {
                "numeric": ["feature_a"],
                "ordinal": [],
                "binary": [],
                "count": [],
                "categorical": [],
            },
            "selected_features": ["feature_a"],
        }

        class _FakeModel:
            def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
                return np.array(
                    [
                        [0.9, 0.1],
                        [0.2, 0.8],
                        [0.1, 0.9],
                        [0.7, 0.3],
                    ]
                )

            def save_model(self, path: Path) -> None:
                Path(path).write_text("{}", encoding="utf-8")

        with (
            mock.patch.object(modeling.pd, "read_csv", return_value=df),
            mock.patch.object(
                modeling,
                "select_modeling_xy",
                return_value=(X_raw, y_raw, feature_spec),
            ),
            mock.patch.object(
                modeling,
                "_fit_xgboost",
                return_value=(
                    _FakeModel(),
                    {
                        **modeling.DEFAULT_XGB_PARAMS,
                        "scale_pos_weight": modeling.DEFAULT_XGB_PARAMS["scale_pos_weight"],
                    },
                ),
            ),
            mock.patch.object(
                modeling,
                "config_fingerprint",
                return_value={"hash": "cfg-hash", "files": {"model_training.json": "abc"}},
            ),
            mock.patch.object(
                modeling,
                "git_provenance",
                return_value={"available": True, "head_commit": "git-sha"},
            ),
        ):
            run_dir = modeling.run_baseline_model(
                input_path=Path("data/processed/7_modeling.csv"),
                output_root=TEST_ARTIFACT_DIR,
                threshold=0.2,
                write_shap=False,
                validation_year=2023,
                test_year=2024,
            )

        manifest = json.loads((run_dir / modeling.RUN_MANIFEST_FILE).read_text(encoding="utf-8"))
        metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))

        self.assertEqual(manifest["status"], "completed")
        self.assertEqual(manifest["config_fingerprint"]["hash"], "cfg-hash")
        self.assertEqual(manifest["code_provenance"]["head_commit"], "git-sha")
        self.assertEqual(manifest["outputs"]["run_manifest_path"], str(run_dir / modeling.RUN_MANIFEST_FILE))
        self.assertEqual(metrics["config_fingerprint"]["hash"], "cfg-hash")
        self.assertEqual(metrics["code_provenance"]["head_commit"], "git-sha")

    def test_main_runs_visualizations_after_training(self) -> None:
        run_dir = Path("artifacts/modeling_runs/demo")
        plot_paths = [run_dir / "plots" / "confusion_matrix.png"]
        feature_spec = {"feature_set_name": "baseline", "selected_features": ["capacity_ratio"]}
        available_columns = pd.DataFrame(columns=["reject", "capacity_ratio", "year"])

        with (
            mock.patch.object(sys, "argv", ["train.py"]),
            mock.patch.object(modeling, "resolve_feature_set", return_value=feature_spec),
            mock.patch.object(modeling.pd, "read_csv", return_value=available_columns),
            mock.patch.object(modeling, "missing_modeling_columns", return_value=[]),
            mock.patch.object(modeling, "run_baseline_model", return_value=run_dir) as run_model,
            mock.patch.object(
                modeling,
                "write_model_run_visualizations",
                return_value=plot_paths,
            ) as visualize_run,
        ):
            modeling.main()

        run_model.assert_called_once()
        visualize_run.assert_called_once_with(run_dir)

    def test_main_validate_only_skips_training_and_visualization(self) -> None:
        feature_spec = {"feature_set_name": "baseline", "selected_features": ["capacity_ratio"]}
        available_columns = pd.DataFrame(columns=["reject", "capacity_ratio", "year"])

        with (
            mock.patch.object(sys, "argv", ["train.py", "--validate-only"]),
            mock.patch.object(modeling, "resolve_feature_set", return_value=feature_spec),
            mock.patch.object(modeling.pd, "read_csv", return_value=available_columns),
            mock.patch.object(modeling, "missing_modeling_columns", return_value=[]),
            mock.patch.object(modeling, "run_baseline_model") as run_model,
            mock.patch.object(modeling, "write_model_run_visualizations") as visualize_run,
        ):
            modeling.main()

        run_model.assert_not_called()
        visualize_run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
