from __future__ import annotations

import unittest
from pathlib import Path

import pandas as pd

from scripts.run_full_pipeline import (
    _audit_threshold_checks,
    _build_validation_report,
    _config_fingerprint,
    _validate_final_output,
    _validate_stage,
)


TEST_ARTIFACT_DIR = Path(__file__).resolve().parent / "_artifacts" / "run_full_pipeline_validation"


class RunFullPipelineValidationTest(unittest.TestCase):
    def test_validate_stage_records_warning_for_unexpected_values(self) -> None:
        df = pd.DataFrame({"status": ["ok", "surprise"]})

        result = _validate_stage(
            "demo_stage",
            df,
            required_columns=["status"],
            validation_rules={
                "allowed_values": {
                    "status": {
                        "values": ["ok"],
                        "level": "warn",
                    }
                }
            },
        )

        self.assertEqual(result["validation_warnings"][0]["column_name"], "status")
        self.assertEqual(result["validation_warnings"][0]["validation_level"], "warn")
        self.assertEqual(result["allowed_value_checks"][0]["unexpected_value_count"], 1)

    def test_validate_stage_raises_for_failed_null_rate_contract(self) -> None:
        df = pd.DataFrame({"status": [None, "ok"]})

        with self.assertRaisesRegex(ValueError, "null rate"):
            _validate_stage(
                "demo_stage",
                df,
                required_columns=["status"],
                validation_rules={
                    "null_rate_max": {
                        "status": {
                            "max": 0.0,
                            "level": "fail",
                        }
                    }
                },
            )

    def test_build_validation_report_keeps_operator_facing_fields(self) -> None:
        report = _build_validation_report(
            {
                "run_directory": "runs/demo",
                "status": "completed",
                "validation_warnings": [],
                "stages": [
                    {
                        "stage_name": "demo_stage",
                        "row_count": 2,
                        "column_count": 1,
                        "null_rate_checks": [{"column_name": "status"}],
                        "allowed_value_checks": [{"column_name": "status"}],
                        "audit_checks": [{"issue_type": "uncategorized_comment"}],
                        "validation_warnings": [],
                        "required_columns_checked": ["status"],
                    }
                ],
            }
        )

        self.assertEqual(report["status"], "completed")
        self.assertEqual(report["stages"][0]["stage_name"], "demo_stage")
        self.assertIn("generated_at_utc", report)
        self.assertIn("config_fingerprint", report)
        self.assertIn("final_output_contract", report)
        self.assertIn("modeling_output_contract", report)
        self.assertNotIn("required_columns_checked", report["stages"][0])
        self.assertEqual(
            report["stages"][0]["audit_checks"],
            [{"issue_type": "uncategorized_comment"}],
        )

    def test_config_fingerprint_hashes_policy_files(self) -> None:
        fingerprint = _config_fingerprint()

        self.assertEqual(fingerprint["file_count"], len(fingerprint["files"]))
        self.assertIn("policies.json", fingerprint["files"])
        self.assertIn("stage_validations.json", fingerprint["files"])
        self.assertRegex(fingerprint["hash"], r"^[0-9a-f]{64}$")

    def test_validate_final_output_contract_checks_required_and_numeric_columns(self) -> None:
        df = pd.DataFrame(
            {
                "source_file": ["demo.xlsx"],
                "year": ["2024"],
                "status": ["ok"],
                "measurement": ["12.5"],
            }
        )

        result = _validate_final_output(
            df,
            contract={
                "min_row_count": 1,
                "required_columns": ["source_file", "year", "status"],
                "numeric_columns": ["year", "measurement"],
                "allowed_values": {"status": {"values": ["ok"]}},
            },
        )

        self.assertEqual(result["validation_level"], "ok")
        self.assertEqual(result["numeric_column_checks"][0]["validation_level"], "ok")

    def test_validate_final_output_contract_raises_for_non_numeric_values(self) -> None:
        df = pd.DataFrame({"source_file": ["demo.xlsx"], "year": ["unknown"]})

        with self.assertRaisesRegex(ValueError, "non-numeric"):
            _validate_final_output(
                df,
                contract={
                    "min_row_count": 1,
                    "required_columns": ["source_file", "year"],
                    "numeric_columns": ["year"],
                },
            )

    def test_audit_threshold_checks_warn_when_issue_rate_is_high(self) -> None:
        TEST_ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
        audit_path = TEST_ARTIFACT_DIR / "warn_audit.csv"
        pd.DataFrame(
            {
                "issue_type": ["uncategorized_comment"],
                "count": [3],
            }
        ).to_csv(audit_path, index=False)

        checks, warnings, failures = _audit_threshold_checks(
            "comment_category_features",
            audit_path,
            row_count=10,
            rules={
                "uncategorized_comment": {
                    "warn_rate": 0.2,
                    "fail_rate": 0.5,
                }
            },
        )

        self.assertEqual(checks[0]["validation_level"], "warn")
        self.assertEqual(checks[0]["audit_rate"], 0.3)
        self.assertEqual(warnings[0]["audit_issue_type"], "uncategorized_comment")
        self.assertEqual(failures, [])

    def test_audit_threshold_checks_fail_when_issue_count_is_too_high(self) -> None:
        TEST_ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
        audit_path = TEST_ARTIFACT_DIR / "fail_audit.csv"
        pd.DataFrame(
            {
                "issue_type": ["rot_keyword_without_parsed_value"],
                "count": [5],
            }
        ).to_csv(audit_path, index=False)

        checks, warnings, failures = _audit_threshold_checks(
            "shell_thickness_clean",
            audit_path,
            row_count=100,
            rules={
                "rot_keyword_without_parsed_value": {
                    "warn_count": 3,
                    "fail_count": 5,
                }
            },
        )

        self.assertEqual(checks[0]["validation_level"], "fail")
        self.assertEqual(warnings, [])
        self.assertEqual(failures[0]["audit_issue_type"], "rot_keyword_without_parsed_value")


if __name__ == "__main__":
    unittest.main()
