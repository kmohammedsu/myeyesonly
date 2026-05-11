from __future__ import annotations

import json
import shutil
import unittest
from pathlib import Path

import pandas as pd

from scripts import visualize_model_run


TEST_ARTIFACT_DIR = Path(__file__).resolve().parent / "_artifacts" / "visualize_model_run"


class VisualizeModelRunTest(unittest.TestCase):
    def tearDown(self) -> None:
        shutil.rmtree(TEST_ARTIFACT_DIR, ignore_errors=True)

    def test_visualize_model_run_writes_protective_shap_plot_when_csv_exists(self) -> None:
        run_dir = TEST_ARTIFACT_DIR / "run"
        run_dir.mkdir(parents=True, exist_ok=True)

        (run_dir / "metrics.json").write_text(
            json.dumps({"test": {"threshold": 0.05}}),
            encoding="utf-8",
        )
        pd.DataFrame(
            {
                "split": ["test", "test", "test", "test"],
                "actual_reject": [1, 0, 1, 0],
                "predicted_reject_probability": [0.8, 0.2, 0.7, 0.1],
            }
        ).to_csv(run_dir / "predictions.csv", index=False)
        pd.DataFrame(
            {
                "feature": ["feature_a", "feature_b", "feature_c"],
                "mean_abs_negative_shap_rejected": [0.7, 0.5, 0.2],
                "mean_negative_shap_rejected": [-0.7, -0.5, -0.2],
            }
        ).to_csv(run_dir / "rejected_shap_protective_feature_importance.csv", index=False)

        outputs = visualize_model_run.visualize_model_run(run_dir, top_n=2)

        protective_plot = run_dir / "plots" / "rejected_shap_protective_importance.png"
        self.assertTrue(protective_plot.exists())
        self.assertIn(protective_plot.resolve(), outputs)


if __name__ == "__main__":
    unittest.main()
