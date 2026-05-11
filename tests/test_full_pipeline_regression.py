from __future__ import annotations

import hashlib
import json
import shutil
import sys
import unittest
import warnings
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import run_full_pipeline


DATA_PROCESSED = ROOT / "data" / "processed"
EXPECTED_CLEAN = DATA_PROCESSED / "2_clean_standardized.csv"
EXPECTED_FINAL = DATA_PROCESSED / "5_shell_thickness.csv"
TEST_OUTPUT_DIR = ROOT / "tests" / "_artifacts" / "full_pipeline_regression"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class FullPipelineRegressionTest(unittest.TestCase):
    def test_outputs_match_known_good_csvs(self) -> None:
        warnings.filterwarnings("ignore", category=ResourceWarning)
        warnings.filterwarnings("ignore", message="Print area cannot be set to Defined name:*")
        shutil.rmtree(TEST_OUTPUT_DIR, ignore_errors=True)
        TEST_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        extract_output = TEST_OUTPUT_DIR / "1_extracted_normalized.csv"
        extract_audit_output = TEST_OUTPUT_DIR / "1_extracted_normalized_audit.csv"
        clean_output = TEST_OUTPUT_DIR / "2_clean_standardized.csv"
        clean_audit_output = TEST_OUTPUT_DIR / "2_clean_standardized_audit.csv"
        value_output = TEST_OUTPUT_DIR / "3_value_transformed.csv"
        value_audit_output = TEST_OUTPUT_DIR / "3_value_transformed_audit.csv"
        comments_output = TEST_OUTPUT_DIR / "4_comment_features.csv"
        comments_audit_output = TEST_OUTPUT_DIR / "4_comment_features_audit.csv"
        final_output = TEST_OUTPUT_DIR / "5_shell_thickness.csv"
        shell_audit_output = TEST_OUTPUT_DIR / "5_shell_thickness_audit.csv"
        feature_output = TEST_OUTPUT_DIR / "6_feature_engineered.csv"
        modeling_output = TEST_OUTPUT_DIR / "7_modeling.csv"
        manifest_path = TEST_OUTPUT_DIR / "run_manifest.json"
        validation_report_path = TEST_OUTPUT_DIR / "validation_report.json"

        result = run_full_pipeline.run(
            root=run_full_pipeline.extraction.DEFAULT_ROOT,
            extract_output=extract_output,
            extract_audit_output=extract_audit_output,
            clean_output=clean_output,
            clean_audit_output=clean_audit_output,
            value_output=value_output,
            value_audit_output=value_audit_output,
            comments_output=comments_output,
            comments_audit_output=comments_audit_output,
            final_output=final_output,
            shell_audit_output=shell_audit_output,
            feature_output=feature_output,
            modeling_output=modeling_output,
            manifest_path=manifest_path,
            validation_report_path=validation_report_path,
        )

        self.assertEqual(result, final_output)
        self.assertTrue(manifest_path.exists(), "Run manifest was not written.")
        self.assertTrue(validation_report_path.exists(), "Validation report was not written.")
        self.assertTrue(extract_audit_output.exists(), "Extraction audit was not written.")
        self.assertTrue(clean_audit_output.exists(), "Clean-standardize audit was not written.")
        self.assertTrue(value_audit_output.exists(), "Value-transform audit was not written.")
        self.assertTrue(comments_audit_output.exists(), "Comment-category audit was not written.")
        self.assertTrue(shell_audit_output.exists(), "Shell parsing audit was not written.")
        self.assertTrue(feature_output.exists(), "Feature output was not written.")
        self.assertTrue(modeling_output.exists(), "Modeling output was not written.")
        extracted_columns = set(pd.read_csv(extract_output, nrows=0).columns)
        self.assertIn("groundline_circumference_in", extracted_columns)
        self.assertIn("source_file", extracted_columns)
        self.assertNotIn("groundline circumference (in)", extracted_columns)
        self.assertEqual(
            sha256(clean_output),
            sha256(EXPECTED_CLEAN),
            "Clean output no longer matches data/processed/2_clean_standardized.csv",
        )
        self.assertEqual(
            sha256(final_output),
            sha256(EXPECTED_FINAL),
            "Final output no longer matches data/processed/5_shell_thickness.csv",
        )

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["status"], "completed")
        self.assertEqual(len(manifest["stages"]), 7)
        self.assertEqual(manifest["stages"][4]["row_count"], 58667)
        self.assertEqual(manifest.get("validation_warnings", []), [])
        self.assertRegex(manifest["config_fingerprint"]["hash"], r"^[0-9a-f]{64}$")
        self.assertIn("stage_validations.json", manifest["config_fingerprint"]["files"])
        self.assertEqual(manifest["final_output_contract"]["validation_level"], "ok")
        self.assertEqual(manifest["final_output_contract"]["missing_required_columns"], [])
        self.assertEqual(manifest["modeling_output_contract"]["validation_level"], "ok")
        self.assertEqual(manifest["modeling_output_contract"]["missing_required_columns"], [])
        self.assertIn("null_rate_checks", manifest["stages"][0])
        self.assertIn("allowed_value_checks", manifest["stages"][-1])
        self.assertIn("audit_checks", manifest["stages"][0])
        self.assertIn("audit_checks", manifest["stages"][1])
        self.assertIn("audit_checks", manifest["stages"][2])
        self.assertIn("audit_checks", manifest["stages"][3])
        self.assertIn("audit_checks", manifest["stages"][4])
        self.assertEqual(manifest["stages"][5]["stage_name"], "feature_engineering")
        self.assertEqual(manifest["stages"][6]["stage_name"], "modeling_features")
        run_directory = Path(manifest["run_directory"])
        self.assertTrue(run_directory.exists(), "Run directory was not created.")
        self.assertTrue(
            (run_directory / final_output.name).exists(),
            "Staged final output was not preserved in the run directory.",
        )
        self.assertEqual(manifest["outputs"]["final_output"], str(final_output))
        self.assertEqual(manifest["outputs"]["extract_audit_output"], str(extract_audit_output))
        self.assertEqual(manifest["outputs"]["clean_audit_output"], str(clean_audit_output))
        self.assertEqual(manifest["outputs"]["value_audit_output"], str(value_audit_output))
        self.assertEqual(manifest["outputs"]["comments_audit_output"], str(comments_audit_output))
        self.assertEqual(manifest["outputs"]["shell_audit_output"], str(shell_audit_output))
        self.assertEqual(manifest["outputs"]["feature_output"], str(feature_output))
        self.assertEqual(manifest["outputs"]["modeling_output"], str(modeling_output))
        self.assertEqual(manifest["staged_outputs"]["final_output"], str(run_directory / final_output.name))
        self.assertEqual(
            manifest["staged_outputs"]["extract_audit_output"],
            str(run_directory / extract_audit_output.name),
        )
        self.assertEqual(
            manifest["staged_outputs"]["clean_audit_output"],
            str(run_directory / clean_audit_output.name),
        )
        self.assertEqual(
            manifest["staged_outputs"]["value_audit_output"],
            str(run_directory / value_audit_output.name),
        )
        self.assertEqual(
            manifest["staged_outputs"]["comments_audit_output"],
            str(run_directory / comments_audit_output.name),
        )
        self.assertEqual(
            manifest["staged_outputs"]["shell_audit_output"],
            str(run_directory / shell_audit_output.name),
        )
        self.assertEqual(
            manifest["staged_outputs"]["feature_output"],
            str(run_directory / feature_output.name),
        )
        self.assertEqual(
            manifest["staged_outputs"]["modeling_output"],
            str(run_directory / modeling_output.name),
        )
        self.assertTrue(
            (run_directory / extract_audit_output.name).exists(),
            "Staged extraction audit was not preserved in the run directory.",
        )
        self.assertTrue(
            (run_directory / clean_audit_output.name).exists(),
            "Staged clean-standardize audit was not preserved in the run directory.",
        )
        self.assertTrue(
            (run_directory / value_audit_output.name).exists(),
            "Staged value-transform audit was not preserved in the run directory.",
        )
        self.assertTrue(
            (run_directory / comments_audit_output.name).exists(),
            "Staged comment-category audit was not preserved in the run directory.",
        )
        self.assertTrue(
            (run_directory / shell_audit_output.name).exists(),
            "Staged shell parsing audit was not preserved in the run directory.",
        )
        self.assertTrue(
            (run_directory / feature_output.name).exists(),
            "Staged feature output was not preserved in the run directory.",
        )
        self.assertTrue(
            (run_directory / modeling_output.name).exists(),
            "Staged modeling output was not preserved in the run directory.",
        )
        self.assertEqual(manifest["outputs"]["validation_report_path"], str(validation_report_path))
        self.assertEqual(
            manifest["staged_outputs"]["validation_report_path"],
            str(run_directory / validation_report_path.name),
        )
        validation_report = json.loads(validation_report_path.read_text(encoding="utf-8"))
        self.assertEqual(validation_report["status"], "completed")
        self.assertEqual(validation_report["validation_warnings"], [])
        self.assertEqual(len(validation_report["stages"]), 7)
        self.assertEqual(
            validation_report["config_fingerprint"]["hash"],
            manifest["config_fingerprint"]["hash"],
        )
        self.assertEqual(validation_report["final_output_contract"]["validation_level"], "ok")
        self.assertEqual(validation_report["modeling_output_contract"]["validation_level"], "ok")
        self.assertIn("audit_checks", validation_report["stages"][0])
        self.assertIn("audit_checks", validation_report["stages"][1])
        self.assertIn("audit_checks", validation_report["stages"][2])
        self.assertIn("promoted_at_utc", manifest)

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(TEST_OUTPUT_DIR, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
