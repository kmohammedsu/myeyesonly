from __future__ import annotations

import unittest

import pandas as pd

from src.pole_inspection.pipeline.value_transform import (
    apply_binary_field_policy,
    apply_guy_marker_policy,
    apply_numeric_field_policy,
    apply_pole_length_policy,
    apply_rare_category_policy,
    apply_simple_replacement_policy,
    build_policy_audit,
)


class PreprocessValueTransformTest(unittest.TestCase):
    def test_numeric_policy_cleans_construction_year(self) -> None:
        result = apply_numeric_field_policy(
            pd.Series(["197", "2205", "unknown", "1999"]),
            "construction_year_of_pole",
        )

        self.assertEqual(result.iloc[0], 1970)
        self.assertEqual(result.iloc[1], 2005)
        self.assertTrue(pd.isna(result.iloc[2]))
        self.assertEqual(result.iloc[3], 1999)

    def test_binary_policy_preserves_reject_not_in_field(self) -> None:
        result = apply_binary_field_policy(
            pd.Series(["yes", "no", "not_in_field"]),
            "reject",
        )

        self.assertEqual(result.tolist(), ["reject", "pass", "not_in_field"])

    def test_pole_length_policy_nulls_and_rounds_to_five_feet(self) -> None:
        result = apply_pole_length_policy(pd.Series(["unknown", "0", "37", "38"]))

        self.assertTrue(pd.isna(result.iloc[0]))
        self.assertTrue(pd.isna(result.iloc[1]))
        self.assertEqual(result.iloc[2], 35)
        self.assertEqual(result.iloc[3], 40)

    def test_guy_marker_policy_applies_collapse_and_final_maps(self) -> None:
        result = apply_guy_marker_policy(pd.Series(["9+", "2", "yes", "no", "custom"]))

        self.assertEqual(result.tolist(), [1, 1, 1, 0, "custom"])

    def test_manufacturer_policy_groups_rare_values_but_keeps_unknown(self) -> None:
        series = pd.Series(["Stella Jones"] * 100 + ["Tiny Mill"] * 99 + ["Unknown"])

        result = apply_rare_category_policy(series, "manufacturer")

        self.assertEqual(result.iloc[0], "Stella Jones")
        self.assertTrue((result.iloc[100:199] == "Other").all())
        self.assertEqual(result.iloc[199], "Unknown")

    def test_original_treatment_policy_forces_no_treatment_to_rare(self) -> None:
        series = pd.Series(["Penta"] * 50 + ["No Treatment"] * 100 + ["Other"] + ["Salt"] * 49)

        result = apply_rare_category_policy(series, "original_treatment")

        self.assertTrue((result.iloc[:50] == "Penta").all())
        self.assertTrue((result.iloc[50:150] == "Rare").all())
        self.assertEqual(result.iloc[150], "Other")
        self.assertTrue((result.iloc[151:] == "Rare").all())

    def test_binary_policy_can_return_unmapped_status_for_audit(self) -> None:
        mapped, status = apply_binary_field_policy(
            pd.Series(["yes", "mystery"]),
            "reject",
            return_status=True,
        )

        self.assertEqual(mapped.tolist(), ["reject", "mystery"])
        self.assertEqual(status.tolist(), ["mapped_true", "unmapped"])

    def test_simple_replacement_policy_flags_suspicious_unmatched_values(self) -> None:
        mapped, status = apply_simple_replacement_policy(
            pd.Series(["no pole eqp", "no equipment id", "12345"]),
            "equipment",
            return_status=True,
        )

        self.assertTrue(pd.isna(mapped.iloc[0]))
        self.assertEqual(mapped.iloc[1], "no equipment id")
        self.assertEqual(mapped.iloc[2], "12345")
        self.assertEqual(status.tolist(), ["replaced", "unmatched_review", "unchanged"])

    def test_policy_audit_summarizes_review_statuses(self) -> None:
        df = pd.DataFrame(
            {
                "source_file": ["a.xlsx", "a.xlsx", "b.xlsx"],
                "source_sheet": ["sheet1", "sheet1", "sheet2"],
            }
        )
        raw = pd.Series(["yes", "mystery", "mystery"])
        mapped = pd.Series(["reject", "mystery", "mystery"])
        status = pd.Series(["mapped_true", "unmapped", "unmapped"])

        audit = build_policy_audit(
            df,
            policy_type="binary_fields",
            column_name="reject",
            raw_series=raw,
            mapped_series=mapped,
            status_series=status,
            review_statuses={"unmapped"},
        )

        self.assertEqual(len(audit), 1)
        self.assertEqual(audit.loc[0, "column_name"], "reject")
        self.assertEqual(audit.loc[0, "issue_type"], "unmapped")
        self.assertEqual(audit.loc[0, "raw_value"], "mystery")
        self.assertEqual(audit.loc[0, "count"], 2)


if __name__ == "__main__":
    unittest.main()
