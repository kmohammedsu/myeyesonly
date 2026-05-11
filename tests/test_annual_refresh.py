from __future__ import annotations

import json
import shutil
import unittest
from pathlib import Path
from unittest import mock

from src.pole_inspection.workflows import annual_refresh


TEST_ARTIFACT_DIR = Path(__file__).resolve().parent / "_artifacts" / "annual_refresh"


class AnnualRefreshWorkflowTest(unittest.TestCase):
    def tearDown(self) -> None:
        shutil.rmtree(TEST_ARTIFACT_DIR, ignore_errors=True)

    def test_run_annual_refresh_tune_mode_runs_pipeline_tuning_promotion_and_training(self) -> None:
        config_path = TEST_ARTIFACT_DIR / "model_training.json"
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(
            json.dumps(
                {
                    "model_training_defaults": {
                        "threshold": 0.12,
                        "xgboost_params": {"n_estimators": 250, "learning_rate": 0.03},
                    }
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        search_result = {
            "search_dir": str(TEST_ARTIFACT_DIR / "search"),
            "summary_path": str(TEST_ARTIFACT_DIR / "search" / "summary.json"),
            "best_candidate": {
                "selected_threshold": 0.18,
                "params": {"n_estimators": 300, "learning_rate": 0.02},
            },
        }
        promotion_result = {
            "run_directory": str(TEST_ARTIFACT_DIR / "promotions" / "2026"),
            "promotion_manifest_path": str(TEST_ARTIFACT_DIR / "promotions" / "2026" / "promotion_manifest.json"),
            "config_path": str(config_path),
            "search_dir": str(TEST_ARTIFACT_DIR / "search"),
            "threshold": 0.18,
            "xgboost_params": {"n_estimators": 300, "learning_rate": 0.02},
        }
        training_result = {
            "model_run_dir": str(TEST_ARTIFACT_DIR / "modeling_runs" / "2026"),
            "plot_paths": [str(TEST_ARTIFACT_DIR / "modeling_runs" / "2026" / "plots" / "a.png")],
            "threshold": 0.18,
            "xgb_params": {"n_estimators": 300, "learning_rate": 0.02},
        }

        with (
            mock.patch.object(
                annual_refresh,
                "run_pipeline_step",
                return_value={
                    "root": "data/raw/Pole Project Seattle U",
                    "modeling_output_path": "data/processed/7_modeling.csv",
                    "pipeline_manifest_path": "artifacts/run_manifest.json",
                    "pipeline_validation_report_path": "artifacts/validation_report.json",
                },
            ) as pipeline_step,
            mock.patch.object(annual_refresh, "run_tuning_step", return_value=search_result) as tuning_step,
            mock.patch.object(
                annual_refresh,
                "promote_tuning_result_step",
                return_value=promotion_result,
            ) as promote_step,
            mock.patch.object(annual_refresh, "train_model_step", return_value=training_result) as train_step,
        ):
            result = annual_refresh.run_annual_refresh(
                modeling_output=Path("data/processed/7_modeling.csv"),
                config_path=config_path,
                annual_output_root=TEST_ARTIFACT_DIR / "annual_runs",
                promotion_output_root=TEST_ARTIFACT_DIR / "promotions",
                mode="tune",
                promote_best=True,
            )

        self.assertEqual(result["promotion_result"]["threshold"], 0.18)
        pipeline_step.assert_called_once()
        tuning_step.assert_called_once()
        promote_step.assert_called_once()
        train_step.assert_called_once()

        manifest = json.loads(Path(result["annual_manifest_path"]).read_text(encoding="utf-8"))
        self.assertEqual(manifest["status"], "completed")
        self.assertEqual([step["step_name"] for step in manifest["steps"]], ["pipeline", "tuning", "promotion", "training"])

    def test_run_annual_refresh_train_mode_uses_current_promoted_config(self) -> None:
        config_path = TEST_ARTIFACT_DIR / "model_training.json"
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(
            json.dumps(
                {
                    "model_training_defaults": {
                        "threshold": 0.07,
                        "xgboost_params": {"n_estimators": 200, "learning_rate": 0.02},
                    }
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        training_result = {
            "model_run_dir": str(TEST_ARTIFACT_DIR / "modeling_runs" / "2026"),
            "plot_paths": [],
            "threshold": 0.07,
            "xgb_params": {"n_estimators": 200, "learning_rate": 0.02},
        }

        with (
            mock.patch.object(
                annual_refresh,
                "run_pipeline_step",
                return_value={
                    "root": "data/raw/Pole Project Seattle U",
                    "modeling_output_path": "data/processed/7_modeling.csv",
                    "pipeline_manifest_path": "artifacts/run_manifest.json",
                    "pipeline_validation_report_path": "artifacts/validation_report.json",
                },
            ) as pipeline_step,
            mock.patch.object(annual_refresh, "run_tuning_step") as tuning_step,
            mock.patch.object(annual_refresh, "promote_tuning_result_step") as promote_step,
            mock.patch.object(annual_refresh, "train_model_step", return_value=training_result) as train_step,
        ):
            result = annual_refresh.run_annual_refresh(
                modeling_output=Path("data/processed/7_modeling.csv"),
                config_path=config_path,
                annual_output_root=TEST_ARTIFACT_DIR / "annual_runs",
                mode="train",
            )

        self.assertIsNone(result["tuning_result"])
        self.assertIsNone(result["promotion_result"])
        pipeline_step.assert_called_once()
        tuning_step.assert_not_called()
        promote_step.assert_not_called()
        train_step.assert_called_once()


if __name__ == "__main__":
    unittest.main()
