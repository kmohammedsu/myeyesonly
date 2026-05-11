from __future__ import annotations

import math
import unittest

import pandas as pd

from src.pole_inspection.pipeline import shell_thickness as shell_thickness_clean


class ShellThicknessCleanTest(unittest.TestCase):
    def assert_parsed_values(
        self,
        text: str,
        *,
        shell: float | None = None,
        rot: float | None = None,
    ) -> None:
        result = shell_thickness_clean.extract_shell_and_rot(text)
        if shell is None:
            self.assertTrue(math.isnan(result["shell_thickness_from_comments"]), text)
        else:
            self.assertAlmostEqual(result["shell_thickness_from_comments"], shell, msg=text)

        if rot is None:
            self.assertTrue(math.isnan(result["shell_rot_depth_from_comments"]), text)
        else:
            self.assertAlmostEqual(result["shell_rot_depth_from_comments"], rot, msg=text)

    def clean_shell_rows(self, rows: list[dict]) -> pd.DataFrame:
        defaults = {
            "comments": "clean pole",
            "shell_thickness_in": float("nan"),
            "shell_rot_depth_in": float("nan"),
            "year": 2021,
            "groundline_circumference_in": 40.0,
            "comment_rotten_zero_shell_butt": False,
        }
        df = pd.DataFrame([{**defaults, **row} for row in rows])
        df = shell_thickness_clean._parse_comment_shell_values(df)
        df = shell_thickness_clean._initialize_clean_columns(df)
        df = shell_thickness_clean._apply_shell_cleanup_rules(df)
        return df.drop(
            columns=[
                "year_bin",
                "shell_thickness_from_comments",
                "shell_rot_depth_from_comments",
            ]
        )

    def test_normalize_comment_standardizes_common_phrases(self) -> None:
        text = "Ground line .5 in depht with hollow heart"
        self.assertEqual(
            shell_thickness_clean.normalize_comment(text),
            "groundline 0.5 in depth with hollowheart",
        )

    def test_extract_shell_and_rot_prefers_explicit_shell_over_minimum(self) -> None:
        result = shell_thickness_clean.extract_shell_and_rot("1 in min shell and 2 in shell")
        self.assertEqual(result["shell_thickness_from_comments"], 2.0)
        self.assertTrue(math.isnan(result["shell_rot_depth_from_comments"]))

    def test_extract_shell_and_rot_finds_average_shell_and_void_depth(self) -> None:
        result = shell_thickness_clean.extract_shell_and_rot("1.5 avg shell with 3 in void")
        self.assertEqual(result["shell_thickness_from_comments"], 1.5)
        self.assertEqual(result["shell_rot_depth_from_comments"], 3.0)

    def test_extract_shell_and_rot_uses_max_depth_from_range(self) -> None:
        result = shell_thickness_clean.extract_shell_and_rot("void from 1 to 3 in with 1.5 avg shell")
        self.assertEqual(result["shell_thickness_from_comments"], 1.5)
        self.assertEqual(result["shell_rot_depth_from_comments"], 3.0)

    def test_extract_shell_thickness_handles_quote_and_average_variants(self) -> None:
        cases = [
            ('heart rot at gl- 3"" avg shell', 3.0),
            ('heart rot at gl- 4"" avg shell', 4.0),
            ('hh at gl 3"" average shell', 3.0),
            ('1"" avg shell/', 1.0),
            ('1"" shell/', 1.0),
            ('1"" shell', 1.0),
            ('-1.6"" shell/', 1.6),
            ('1.75"" avg shell/', 1.75),
            ('-1.8 "" avg shell/', 1.8),
            ("-0.75 inches of shell remaining", 0.75),
            ("heart rot below ground with a 2 inch shell", 2.0),
            ("heart rot below ground with a shell of 1.75 inches", 1.75),
            ("hollow top, heart rot below ground with a shell of 2 inches", 2.0),
            ("1.5 av shell", 1.5),
            ("1.5 inch shell", 1.5),
            ("1.5inch shell av", 1.5),
            ("1.75in av shell", 1.75),
            ("-1.3' avg shell/", 1.3),
            ("heart rot below ground-1.5 inches of avereage shell", 1.5),
            ('hr-1.25"" est shell/', 1.25),
            ('heart rot above ground-1.75"" avg sh/ grade b strgth adj', 1.75),
            ('hr- 1.5""shell/', 1.5),
        ]

        for text, expected in cases:
            with self.subTest(text=text):
                self.assert_parsed_values(text, shell=expected)

    def test_shell_rot_phrases_parse_as_rot_depth_not_shell_thickness(self) -> None:
        cases = [
            ('2"" shell rot', 2.0),
            ('shell rot below gl-4""', 4.0),
            ('shell rot below gl- 3""/', 3.0),
            ("shell rot 4 inches deep by 5 inches wide", 4.0),
            ('shell rot 4""/', 4.0),
            ('shellrot 4""/', 4.0),
        ]

        for text, expected in cases:
            with self.subTest(text=text):
                self.assert_parsed_values(text, rot=expected)

    def test_shell_rot_depth_does_not_consume_following_shell_thickness(self) -> None:
        self.assert_parsed_values(
            "shell rot below ground with 1/2 inch shell, rotten top, stolen ground",
            shell=0.5,
        )
        self.assert_parsed_values(
            "priority reject 3 inch shell rot below ground, heart rot 6 inch shell",
            shell=6.0,
            rot=3.0,
        )

    def test_void_and_pocket_quote_depth_variants_parse_as_rot_depth(self) -> None:
        cases = [
            ('1"" void at gl', 1.0),
            ('1.5"" void at gl', 1.5),
            ("3\u201d pocket below ground", 3.0),
            ('4"" void', 4.0),
            ('1\'"" void at gl', 1.0),
            ('shell rot 3-4"" deep', 4.0),
        ]

        for text, expected in cases:
            with self.subTest(text=text):
                self.assert_parsed_values(text, rot=expected)

    def test_run_uses_2020_comment_shell_value(self) -> None:
        result = self.clean_shell_rows(
            [
                {
                    "comments": "1.5 avg shell with 3 in void",
                    "shell_thickness_in": 99.0,
                    "shell_rot_depth_in": 0.0,
                    "year": 2021,
                }
            ]
        )

        self.assertEqual(result.loc[0, "shell_thickness_in_clean"], 1.5)
        self.assertEqual(result.loc[0, "shell_thickness_status"], "changed_w_comments")
        self.assertEqual(result.loc[0, "shell_rot_depth_in_clean"], 3.0)
        self.assertEqual(result.loc[0, "shell_rot_depth_status"], "changed_w_comments")

    def test_run_calculates_2016_2019_shell_from_rot_depth(self) -> None:
        result = self.clean_shell_rows(
            [
                {
                    "shell_thickness_in": 9.99,
                    "shell_rot_depth_in": 3.0,
                    "year": 2018,
                    "groundline_circumference_in": 40.0,
                }
            ]
        )
        expected = ((40.0 / math.pi) - 3.0) / 2

        self.assertAlmostEqual(result.loc[0, "shell_thickness_in_clean"], expected)
        self.assertEqual(result.loc[0, "shell_thickness_status"], "calc_from_shellrot")

    def test_run_marks_unresolved_2016_2019_sentinel_shell_as_not_recorded(self) -> None:
        result = self.clean_shell_rows(
            [
                {
                    "shell_thickness_in": 9.99,
                    "shell_rot_depth_in": float("nan"),
                    "year": 2018,
                }
            ]
        )

        self.assertTrue(math.isnan(result.loc[0, "shell_thickness_in_clean"]))
        self.assertEqual(result.loc[0, "shell_thickness_status"], "not_recorded_by_insp")

    def test_shell_parsing_audit_captures_keyword_comments_without_values(self) -> None:
        df = pd.DataFrame(
            {
                "source_file": ["demo.xlsx", "demo.xlsx"],
                "source_sheet": ["2024", "2024"],
                "comments": ["shell appears thin", "void at groundline"],
            }
        )
        parsed = shell_thickness_clean._parse_comment_shell_values(df)

        audit = shell_thickness_clean.build_shell_parsing_audit(parsed)

        self.assertEqual(set(audit["issue_type"]), {
            "shell_keyword_without_parsed_value",
            "rot_keyword_without_parsed_value",
        })
        self.assertIn("shell_thickness_from_comments", set(audit["column_name"]))
        self.assertIn("shell_rot_depth_from_comments", set(audit["column_name"]))

    def test_shell_measurement_with_heart_rot_is_not_rot_depth_audit_noise(self) -> None:
        df = pd.DataFrame(
            {
                "source_file": ["demo.xlsx"] * 8,
                "source_sheet": ["2024"] * 8,
                "comments": [
                    'heart rot at gl- 3"" avg shell',
                    "int hh at gl 3 inch shell average/ load without decay 72%",
                    '1"" avg shell at 15-24 inches. carpenter ants/ load without decay 56%',
                    '1"" avg shell at gl. wood pin primary rotten/ load without decay 48%',
                    "1.5 inch shell av at 4ft. carpenter ant galleries/ load without decay 48%",
                    "1.5 in shell average at gl/ grade b strgth adjload 46%/ load without decay 25%",
                    "1.75 in av shell below gl/ grade b strgth adjload 54%/ without decay 42%",
                    "2inch shell avg to 2ft. carpenter ant galleries/ load without decay 74%",
                ],
            }
        )
        parsed = shell_thickness_clean._parse_comment_shell_values(df)

        audit = shell_thickness_clean.build_shell_parsing_audit(parsed)

        self.assertTrue(audit.empty)

    def test_shell_measurement_with_explicit_decay_depth_still_parses_rot_depth(self) -> None:
        self.assert_parsed_values(
            "1in av shell groundline/ 3inch wide 10inch deep exposed decay",
            shell=1.0,
            rot=10.0,
        )


if __name__ == "__main__":
    unittest.main()
