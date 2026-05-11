from __future__ import annotations

import unittest

import pandas as pd
import spacy
from spacy.matcher import PhraseMatcher

from src.pole_inspection.pipeline.comment_features import (
    DEFAULT_COMMENT_CONFIG_PATH,
    CommentCategoryExtractor,
    _is_thin_shell,
    _parse_inches,
    build_comment_category_audit,
    load_comment_category_config,
)


def build_test_extractor() -> CommentCategoryExtractor:
    nlp = spacy.blank("en")
    matcher = PhraseMatcher(nlp.vocab, attr="LOWER")
    matcher.add("woodpecker_damage", [nlp.make_doc("woodpecker hole")])
    return CommentCategoryExtractor(
        nlp=nlp,
        matcher=matcher,
        category_dict={"woodpecker_damage": ["woodpecker hole"]},
        regex_patterns=[],
    )


class CommentCategoryFeaturesTest(unittest.TestCase):
    def test_load_comment_category_config_reads_policy_config(self) -> None:
        self.assertNotEqual(DEFAULT_COMMENT_CONFIG_PATH.name, "nlp.py")

        category_dict, regex_patterns, _, _ = load_comment_category_config(
            DEFAULT_COMMENT_CONFIG_PATH.resolve()
        )
        self.assertIn("woodpecker_damage", category_dict)
        self.assertGreater(len(regex_patterns), 0)
        self.assertTrue(all(category == category.lower() for _, category in regex_patterns))
        self.assertTrue(all(" " not in category for _, category in regex_patterns))

    def test_comment_category_config_includes_thin_shell_policy(self) -> None:
        _, _, feature_name, threshold = load_comment_category_config(
            DEFAULT_COMMENT_CONFIG_PATH.resolve()
        )

        self.assertEqual(feature_name, "shell_thickness_2_inches")
        self.assertEqual(threshold, 2.0)

    def test_parse_inches_handles_fraction_formats(self) -> None:
        self.assertEqual(_parse_inches("1/2"), 0.5)
        self.assertEqual(_parse_inches("1 1/2"), 1.5)
        self.assertEqual(_parse_inches(".75"), 0.75)

    def test_is_thin_shell_uses_strictly_less_than_two_inches(self) -> None:
        self.assertTrue(_is_thin_shell("pole has 1 1/2 in shell"))
        self.assertFalse(_is_thin_shell("pole has 2 in shell"))

    def test_add_features_creates_boolean_columns_and_counts(self) -> None:
        extractor = build_test_extractor()
        df = pd.DataFrame(
            {
                "comments": [
                    "Woodpecker hole with 1 1/2 in shell",
                    "clean pole",
                ]
            }
        )

        result = extractor.add_features(df)

        self.assertTrue(result.loc[0, "comment_woodpecker_damage"])
        self.assertTrue(result.loc[0, "comment_shell_thickness_2_inches"])
        self.assertFalse(result.loc[1, "comment_woodpecker_damage"])
        self.assertEqual(
            result.loc[0, "comment_categories"],
            ["shell_thickness_2_inches", "woodpecker_damage"],
        )
        self.assertEqual(result.loc[0, "comment_category_count"], 2)
        self.assertEqual(result.loc[1, "comment_category_count"], 0)

    def test_regex_categories_are_used_as_given_from_config(self) -> None:
        nlp = spacy.blank("en")
        extractor = CommentCategoryExtractor(
            nlp=nlp,
            matcher=PhraseMatcher(nlp.vocab, attr="LOWER"),
            category_dict={},
            regex_patterns=[(r"\bfire\b", "fire_damage")],
        )

        result = extractor.add_features(pd.DataFrame({"comments": ["fire at pole"]}))

        self.assertTrue(result.loc[0, "comment_fire_damage"])
        self.assertEqual(result.loc[0, "comment_categories"], ["fire_damage"])

    def test_comment_audit_captures_uncategorized_non_empty_comments(self) -> None:
        extractor = build_test_extractor()
        result = extractor.add_features(
            pd.DataFrame(
                {
                    "source_file": ["demo.xlsx", "demo.xlsx"],
                    "source_sheet": ["2024", "2024"],
                    "comments": ["clean pole", "woodpecker hole"],
                }
            )
        )

        audit = build_comment_category_audit(result)

        self.assertEqual(len(audit), 1)
        self.assertEqual(audit.loc[0, "stage_name"], "comment_category_features")
        self.assertEqual(audit.loc[0, "issue_type"], "uncategorized_comment")
        self.assertEqual(audit.loc[0, "raw_value"], "clean pole")
        self.assertEqual(audit.loc[0, "count"], 1)


if __name__ == "__main__":
    unittest.main()
