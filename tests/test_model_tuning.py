from __future__ import annotations

import json
import shutil
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

from src.pole_inspection.modeling import tuning
from src.pole_inspection.modeling import train as modeling


TEST_ARTIFACT_DIR = Path(__file__).resolve().parent / "_artifacts" / "model_tuning"


class ModelTuningTest(unittest.TestCase):
    def tearDown(self) -> None:
        shutil.rmtree(TEST_ARTIFACT_DIR, ignore_errors=True)

    def test_build_search_candidates_starts_with_current_default_model(self) -> None:
        candidates = tuning.build_search_candidates(iterations=3, random_state=7)

        self.assertEqual(candidates[0]["n_estimators"], modeling.DEFAULT_XGB_PARAMS["n_estimators"])
        self.assertEqual(candidates[0]["learning_rate"], modeling.DEFAULT_XGB_PARAMS["learning_rate"])
        self.assertEqual(candidates[0]["scale_pos_weight"], modeling.DEFAULT_XGB_PARAMS["scale_pos_weight"])
        self.assertEqual(len(candidates), 3)

    def test_select_recall_threshold_honors_min_precision_when_possible(self) -> None:
        y_true = pd.Series([1, 1, 1, 0, 0])
        probabilities = pd.Series([0.90, 0.70, 0.60, 0.55, 0.10])
        result = tuning.select_recall_threshold(
            y_true,
            probabilities,
            thresholds=[0.80, 0.65, 0.50],
            min_precision=0.8,
        )

        self.assertEqual(result["threshold"], 0.65)
        self.assertTrue(result["constraint_met"])
        self.assertFalse(result["used_precision_fallback"])
        self.assertAlmostEqual(result["recall"], 2 / 3)

    def test_select_recall_threshold_falls_back_when_precision_constraint_is_unmet(self) -> None:
        y_true = pd.Series([1, 1, 0])
        probabilities = pd.Series([0.60, 0.40, 0.50])
        result = tuning.select_recall_threshold(
            y_true,
            probabilities,
            thresholds=[0.50, 0.40],
            min_precision=0.9,
        )

        self.assertEqual(result["threshold"], 0.4)
        self.assertFalse(result["constraint_met"])
        self.assertTrue(result["used_precision_fallback"])
        self.assertEqual(result["recall"], 1.0)

    def test_run_recall_search_writes_artifacts_and_trains_best_model(self) -> None:
        dataset = tuning.SearchDataset(
            X_model=pd.DataFrame(),
            y=pd.Series(dtype="int64"),
            split_labels=pd.Series(dtype="object"),
            feature_spec={"feature_set_name": "baseline"},
            split_info={"validation_year": 2024, "test_year": 2025},
            auto_scale_pos_weight=5.0,
        )
        candidates = [
            {"n_estimators": 500, "learning_rate": 0.05, "scale_pos_weight_multiplier": 1.0},
            {"n_estimators": 700, "learning_rate": 0.03, "scale_pos_weight_multiplier": 1.5},
        ]
        rows = [
            {
                "candidate_id": 1,
                "status": "ok",
                "feature_set_name": "baseline",
                "selected_threshold": 0.30,
                "precision_constraint_met": True,
                "used_precision_fallback": False,
                "scale_pos_weight_multiplier": 1.0,
                "scale_pos_weight": 5.0,
                "n_estimators": 500,
                "learning_rate": 0.05,
                "validation_recall": 0.82,
                "validation_precision": 0.71,
                "validation_average_precision": 0.85,
                "test_recall": 0.79,
                "test_precision": 0.69,
                "test_average_precision": 0.83,
            },
            {
                "candidate_id": 2,
                "status": "ok",
                "feature_set_name": "baseline",
                "selected_threshold": 0.22,
                "precision_constraint_met": True,
                "used_precision_fallback": False,
                "scale_pos_weight_multiplier": 1.5,
                "scale_pos_weight": 7.5,
                "n_estimators": 700,
                "learning_rate": 0.03,
                "validation_recall": 0.91,
                "validation_precision": 0.67,
                "validation_average_precision": 0.84,
                "test_recall": 0.86,
                "test_precision": 0.65,
                "test_average_precision": 0.81,
            },
        ]
        final_run_dir = Path("artifacts/modeling_runs/best")
        plot_paths = [final_run_dir / "plots" / "confusion_matrix.png"]

        with (
            mock.patch.object(tuning, "load_search_dataset", return_value=dataset),
            mock.patch.object(tuning, "build_search_candidates", return_value=candidates),
            mock.patch.object(tuning, "evaluate_search_candidate", side_effect=rows),
            mock.patch.object(tuning.modeling, "run_baseline_model", return_value=final_run_dir) as run_model,
            mock.patch.object(
                tuning.modeling,
                "write_model_run_visualizations",
                return_value=plot_paths,
            ) as visualize_run,
            mock.patch.object(
                tuning,
                "config_fingerprint",
                return_value={"hash": "abc123", "files": {"model_training.json": "deadbeef"}},
            ),
            mock.patch.object(
                tuning,
                "git_provenance",
                return_value={"available": True, "head_commit": "1234567890abcdef"},
            ),
        ):
            result = tuning.run_recall_search(
                input_path=Path("data/processed/7_modeling.csv"),
                search_output_root=TEST_ARTIFACT_DIR,
                model_output_root=TEST_ARTIFACT_DIR / "best_model",
                iterations=2,
                min_precision=0.6,
                train_best_model=True,
                write_shap=False,
            )

        summary_path = Path(result["summary_path"])
        leaderboard_path = Path(result["leaderboard_path"])
        best_params_path = Path(result["best_params_path"])
        best_threshold_path = Path(result["best_threshold_path"])

        self.assertTrue(summary_path.exists())
        self.assertTrue(leaderboard_path.exists())
        self.assertTrue(best_params_path.exists())
        self.assertTrue(best_threshold_path.exists())
        self.assertEqual(result["best_candidate"]["candidate_id"], 2)
        run_model.assert_called_once()
        visualize_run.assert_called_once_with(final_run_dir)

        best_params = json.loads(best_params_path.read_text(encoding="utf-8"))
        self.assertEqual(best_params["n_estimators"], 700)
        self.assertAlmostEqual(best_params["scale_pos_weight"], 7.5)

        best_threshold = json.loads(best_threshold_path.read_text(encoding="utf-8"))
        self.assertAlmostEqual(best_threshold["selected_threshold"], 0.22)
        self.assertTrue(best_threshold["precision_constraint_met"])

        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        self.assertEqual(summary["config_fingerprint"]["hash"], "abc123")
        self.assertEqual(summary["code_provenance"]["head_commit"], "1234567890abcdef")

        search_manifest_path = summary_path.parent / "search_manifest.json"
        search_manifest = json.loads(search_manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(search_manifest["status"], "completed")
        self.assertEqual(search_manifest["config_fingerprint"]["hash"], "abc123")
        self.assertEqual(search_manifest["best_candidate"]["candidate_id"], 2)


if __name__ == "__main__":
    unittest.main()
