from __future__ import annotations

import shutil
import unittest
from pathlib import Path

import pandas as pd

from src.pole_inspection.pipeline import extraction


TEST_ARTIFACT_DIR = Path(__file__).resolve().parent / "_artifacts" / "extraction"


class ExtractionAuditTest(unittest.TestCase):
    def setUp(self) -> None:
        shutil.rmtree(TEST_ARTIFACT_DIR, ignore_errors=True)
        TEST_ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    def test_run_audits_fuzzy_and_unrecognized_columns(self) -> None:
        root = TEST_ARTIFACT_DIR / "raw"
        workbook_dir = root / "2024 Results by Circuit" / "Demo"
        workbook_dir.mkdir(parents=True, exist_ok=True)
        workbook_path = workbook_dir / "Demo Results.xlsx"
        output_path = TEST_ARTIFACT_DIR / "extracted.csv"
        audit_path = TEST_ARTIFACT_DIR / "extracted_audit.csv"

        pd.DataFrame(
            {
                "Pole #": ["100"],
                "Comments": ["clean pole"],
                "ground line circumference (in)": [40],
                "Unknown Surprise Column": ["ignored"],
            }
        ).to_excel(workbook_path, index=False)

        result = extraction.run(
            root=root,
            output_csv=output_path,
            audit_output_path=audit_path,
        )
        audit = pd.read_csv(audit_path)

        self.assertEqual(len(result), 1)
        self.assertIn("groundline_circumference_in", result.columns)
        self.assertNotIn("unknown_surprise_column", result.columns)
        self.assertEqual(
            set(audit["issue_type"]),
            {"fuzzy_column_match", "unrecognized_column"},
        )

    def test_run_writes_failure_audit_before_raising(self) -> None:
        root = TEST_ARTIFACT_DIR / "raw"
        workbook_dir = root / "2024 Results by Circuit" / "Broken"
        workbook_dir.mkdir(parents=True, exist_ok=True)
        workbook_path = workbook_dir / "Broken Results.xlsx"
        workbook_path.write_text("not an excel workbook", encoding="utf-8")
        audit_path = TEST_ARTIFACT_DIR / "extracted_audit.csv"

        with self.assertRaises(RuntimeError):
            extraction.run(
                root=root,
                output_csv=TEST_ARTIFACT_DIR / "extracted.csv",
                audit_output_path=audit_path,
            )

        audit = pd.read_csv(audit_path)
        self.assertEqual(audit.loc[0, "issue_type"], "file_open_failed")

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(TEST_ARTIFACT_DIR, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
