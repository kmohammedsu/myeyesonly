from __future__ import annotations

import json
import shutil
import unittest
from pathlib import Path

from src.pole_inspection.modeling import promotion


TEST_ARTIFACT_DIR = Path(__file__).resolve().parent / "_artifacts" / "model_promotion"


class ModelPromotionTest(unittest.TestCase):
    def tearDown(self) -> None:
        shutil.rmtree(TEST_ARTIFACT_DIR, ignore_errors=True)

    def test_promote_search_result_updates_model_training_config_and_writes_manifest(self) -> None:
        search_dir = TEST_ARTIFACT_DIR / "search"
        search_dir.mkdir(parents=True, exist_ok=True)
        config_path = TEST_ARTIFACT_DIR / "model_training.json"
        config_path.write_text(
            json.dumps(
                {
                    "model_training_defaults": {
                        "threshold": 0.5,
                        "xgboost_params": {"n_estimators": 100, "learning_rate": 0.1},
                    }
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        (search_dir / "best_params.json").write_text(
            json.dumps({"n_estimators": 300, "learning_rate": 0.02, "scale_pos_weight": 4.0}, indent=2),
            encoding="utf-8",
        )
        (search_dir / "best_threshold.json").write_text(
            json.dumps(
                {
                    "selected_threshold": 0.15,
                    "precision_constraint_met": True,
                    "used_precision_fallback": False,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        (search_dir / "summary.json").write_text(
            json.dumps(
                {
                    "best_candidate": {
                        "candidate_id": 3,
                        "validation": {"recall": 0.91, "precision": 0.66},
                        "test": {"recall": 0.88, "precision": 0.64},
                    }
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        result = promotion.promote_search_result(
            search_dir=search_dir,
            config_path=config_path,
            promotion_output_root=TEST_ARTIFACT_DIR / "promotions",
        )

        updated = json.loads(config_path.read_text(encoding="utf-8"))
        defaults = updated["model_training_defaults"]
        self.assertAlmostEqual(defaults["threshold"], 0.15)
        self.assertEqual(defaults["xgboost_params"]["n_estimators"], 300)
        self.assertEqual(defaults["promotion_metadata"]["candidate_id"], 3)
        self.assertEqual(
            defaults["promotion_metadata"]["promoted_from_search_run"],
            str(search_dir.resolve()),
        )

        manifest = json.loads(Path(result["promotion_manifest_path"]).read_text(encoding="utf-8"))
        self.assertEqual(manifest["status"], "completed")
        self.assertEqual(manifest["promoted_threshold"], 0.15)


if __name__ == "__main__":
    unittest.main()
