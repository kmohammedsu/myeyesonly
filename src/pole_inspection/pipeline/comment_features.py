from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import pandas as pd
import spacy
from spacy.language import Language
from spacy.matcher import PhraseMatcher

from src.pole_inspection.utils.policy_helpers import (
    CONFIG_DIR,
    default_pipeline_audit_output_path,
    load_policies,
)


DEFAULT_INPUT = Path("data/processed/3_value_transformed.csv")
DEFAULT_OUTPUT = Path("data/processed/4_comment_features.csv")
DEFAULT_COMMENT_COLUMN = "comments"
DEFAULT_COMMENT_CONFIG_PATH = CONFIG_DIR / "policies.json"
THIN_SHELL_FEATURE = "shell_thickness_2_inches"
AUDIT_COLUMNS = [
    "stage_name",
    "policy_type",
    "column_name",
    "issue_type",
    "raw_value",
    "mapped_value",
    "count",
    "example_source_file",
    "example_source_sheet",
]


def default_audit_output_path(output_path: Path) -> Path:
    return default_pipeline_audit_output_path(output_path)


def _empty_audit() -> pd.DataFrame:
    return pd.DataFrame(columns=AUDIT_COLUMNS)


def _has_text(value: object) -> bool:
    if not isinstance(value, str):
        return False
    text = value.strip().lower()
    return bool(text) and text not in {"nan", "none", "null"}


def build_comment_category_audit(
    df: pd.DataFrame,
    comment_column: str = DEFAULT_COMMENT_COLUMN,
) -> pd.DataFrame:
    category_count_column = "comment_category_count"
    if comment_column not in df.columns or category_count_column not in df.columns:
        return _empty_audit()

    mask = df[comment_column].apply(_has_text) & df[category_count_column].fillna(0).eq(0)
    if not mask.any():
        return _empty_audit()

    audit = pd.DataFrame(
        {
            "stage_name": "comment_category_features",
            "policy_type": "comment_categorization",
            "column_name": comment_column,
            "issue_type": "uncategorized_comment",
            "raw_value": df.loc[mask, comment_column].astype(str),
            "mapped_value": "",
            "example_source_file": (
                df.loc[mask, "source_file"].astype(str) if "source_file" in df.columns else ""
            ),
            "example_source_sheet": (
                df.loc[mask, "source_sheet"].astype(str) if "source_sheet" in df.columns else ""
            ),
        }
    )

    group_cols = [
        "stage_name",
        "policy_type",
        "column_name",
        "issue_type",
        "raw_value",
        "mapped_value",
    ]
    audit = (
        audit.groupby(group_cols, dropna=False)
        .agg(
            count=("raw_value", "size"),
            example_source_file=("example_source_file", "first"),
            example_source_sheet=("example_source_sheet", "first"),
        )
        .reset_index()
        .sort_values(["count", "raw_value"], ascending=[False, True])
    )
    return audit[AUDIT_COLUMNS]


def write_comment_category_audit(df: pd.DataFrame, output_path: Path) -> pd.DataFrame:
    audit = build_comment_category_audit(df)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    audit.to_csv(output_path, index=False)
    return audit


@lru_cache(maxsize=4)
def load_comment_category_config(
    config_path: str | Path = DEFAULT_COMMENT_CONFIG_PATH,
) -> tuple[dict[str, list[str]], list[tuple[str, str]], str, float]:
    policies = load_policies(Path(config_path))
    config = policies["comment_categories"]

    category_dict = config["category_dict"]
    raw_regex_patterns = config["regex_patterns"]
    thin_shell_config = config.get("thin_shell", {})
    thin_shell_feature = thin_shell_config.get("feature_name", THIN_SHELL_FEATURE)
    thin_shell_threshold = float(thin_shell_config.get("threshold_inches", 2.0))

    if not isinstance(category_dict, dict):
        raise TypeError("comment_categories.category_dict must be a dict.")
    if not isinstance(raw_regex_patterns, list):
        raise TypeError("comment_categories.regex_patterns must be a list.")

    regex_patterns = [(item["pattern"], item["category"]) for item in raw_regex_patterns]
    return category_dict, regex_patterns, thin_shell_feature, thin_shell_threshold


def _parse_inches(raw: str) -> float | None:
    raw = raw.strip().lower()

    frac = re.match(r"^(\d+)\s*/\s*(\d+)$", raw)
    if frac:
        return int(frac.group(1)) / int(frac.group(2))

    mixed = re.match(r"^(\d+)\s+(\d+)\s*/\s*(\d+)$", raw)
    if mixed:
        return int(mixed.group(1)) + int(mixed.group(2)) / int(mixed.group(3))

    num = re.match(r"^(\d+\.?\d*|\.\d+)", raw)
    if num:
        return float(num.group(1))

    return None


_SHELL_WITH_VALUE = re.compile(
    r'(?:shell\s+([\d./\s]+)\s*(?:in|inch|"))|(?:([\d./\s]+)\s*(?:in|inch|")\s*shell)',
    re.IGNORECASE,
)


def _is_thin_shell(text: str, threshold: float = 2.0) -> bool:
    for match in _SHELL_WITH_VALUE.finditer(text):
        raw = (match.group(1) or match.group(2) or "").strip()
        value = _parse_inches(raw)
        if value is not None and value < threshold:
            return True
    return False


def _build_matcher(nlp: Language, category_dict: dict[str, list[str]]) -> PhraseMatcher:
    matcher = PhraseMatcher(nlp.vocab, attr="LEMMA")
    for category, phrases in category_dict.items():
        patterns = [nlp(phrase.lower()) for phrase in phrases]
        matcher.add(category, patterns)
    return matcher


@dataclass
class CommentCategoryExtractor:
    nlp: Language
    matcher: PhraseMatcher
    category_dict: dict[str, list[str]]
    regex_patterns: list[tuple[str, str]]
    thin_shell_feature: str = THIN_SHELL_FEATURE
    thin_shell_threshold: float = 2.0

    @classmethod
    def from_config(
        cls,
        config_path: Path | str = DEFAULT_COMMENT_CONFIG_PATH,
        model_name: str = "en_core_web_sm",
    ) -> "CommentCategoryExtractor":
        category_dict, regex_patterns, thin_shell_feature, thin_shell_threshold = (
            load_comment_category_config(Path(config_path).resolve())
        )
        nlp = spacy.load(model_name, disable=["ner", "parser"])
        matcher = _build_matcher(nlp, category_dict)
        return cls(
            nlp=nlp,
            matcher=matcher,
            category_dict=category_dict,
            regex_patterns=regex_patterns,
            thin_shell_feature=thin_shell_feature,
            thin_shell_threshold=thin_shell_threshold,
        )

    @property
    def category_names(self) -> list[str]:
        names = set(self.category_dict)
        names.update(category for _, category in self.regex_patterns)
        names.add(self.thin_shell_feature)
        return sorted(names)

    def extract_categories(self, text: object) -> list[str]:
        if not isinstance(text, str) or not text.strip():
            return []

        doc = self.nlp(text.lower())
        found: set[str] = set()

        for match_id, _start, _end in self.matcher(doc):
            found.add(self.nlp.vocab.strings[match_id])

        for pattern, category in self.regex_patterns:
            if re.search(pattern, text, re.IGNORECASE):
                found.add(category)

        if _is_thin_shell(text, threshold=self.thin_shell_threshold):
            found.add(self.thin_shell_feature)

        return sorted(found)

    def transform(self, comments: pd.Series) -> pd.DataFrame:
        categories = comments.apply(self.extract_categories)
        feature_columns = self.category_names

        feature_frame = pd.DataFrame(
            False,
            index=comments.index,
            columns=feature_columns,
            dtype=bool,
        )
        exploded = categories.explode().dropna()

        if not exploded.empty:
            indicator = pd.crosstab(exploded.index, exploded).astype(bool)
            indicator = indicator.reindex(columns=feature_columns, fill_value=False)
            feature_frame.loc[indicator.index, indicator.columns] = indicator

        feature_frame["comment_categories"] = categories
        feature_frame["comment_categories_str"] = categories.apply(lambda values: "; ".join(values))
        feature_frame["comment_category_count"] = categories.apply(len).astype("Int64")
        return feature_frame

    def add_features(
        self,
        df: pd.DataFrame,
        comment_column: str = DEFAULT_COMMENT_COLUMN,
        prefix: str = "comment_",
    ) -> pd.DataFrame:
        if comment_column not in df.columns:
            raise KeyError(f"Column {comment_column!r} not found in dataframe.")

        feature_frame = self.transform(df[comment_column])

        metadata_columns = {
            "comment_categories",
            "comment_categories_str",
            "comment_category_count",
        }
        rename_map = {
            column: f"{prefix}{column}"
            for column in feature_frame.columns
            if column not in metadata_columns
        }
        feature_frame = feature_frame.rename(columns=rename_map)

        collisions = sorted(set(feature_frame.columns) & set(df.columns))
        if collisions:
            collision_list = ", ".join(collisions[:8])
            raise ValueError(
                "Feature columns would overwrite existing dataframe columns. "
                f"Conflicts: {collision_list}"
            )

        return pd.concat([df.copy(), feature_frame], axis=1)


def run(
    input_path: Path = DEFAULT_INPUT,
    output_path: Path = DEFAULT_OUTPUT,
    comment_column: str = DEFAULT_COMMENT_COLUMN,
    prefix: str = "comment_",
    comment_config_path: Path | str = DEFAULT_COMMENT_CONFIG_PATH,
    audit_output_path: Path | None = None,
) -> pd.DataFrame:
    df = pd.read_csv(input_path, low_memory=False)
    audit_output_path = audit_output_path or default_audit_output_path(output_path)
    extractor = CommentCategoryExtractor.from_config(config_path=comment_config_path)
    result = extractor.add_features(df, comment_column=comment_column, prefix=prefix)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    write_comment_category_audit(result, audit_output_path)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create boolean comment-category features from inspection comments."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--comment-column", default=DEFAULT_COMMENT_COLUMN)
    parser.add_argument(
        "--prefix",
        default="comment_",
        help="Prefix added to boolean category columns to avoid collisions.",
    )
    parser.add_argument(
        "--comment-config-path",
        type=Path,
        default=DEFAULT_COMMENT_CONFIG_PATH,
        help="Path to the comment-category JSON config or policy index.",
    )
    parser.add_argument("--audit-output", type=Path, default=None)
    args = parser.parse_args()

    result = run(
        input_path=args.input,
        output_path=args.output,
        comment_column=args.comment_column,
        prefix=args.prefix,
        comment_config_path=args.comment_config_path,
        audit_output_path=args.audit_output,
    )
    print(f"wrote {len(result):,} rows to {args.output}")


if __name__ == "__main__":
    main()
