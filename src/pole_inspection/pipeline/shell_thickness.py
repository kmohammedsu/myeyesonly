from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.pole_inspection.utils.policy_helpers import default_pipeline_audit_output_path


DEFAULT_INPUT = Path("data/processed/4_comment_features.csv")
DEFAULT_OUTPUT = Path("data/processed/5_shell_thickness.csv")
NUM = r"(?:\d+\s+\d+/\d+|\d+/\d+|(?:\d*\.\d+|\d+))"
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
YEAR_BINS = [2012, 2015, 2019, 2025]
YEAR_LABEL_2013_2015 = "2013-2015"
YEAR_LABEL_2016_2019 = "2016-2019"
YEAR_LABEL_2020_2025 = "2020-2025"
YEAR_LABELS = [YEAR_LABEL_2013_2015, YEAR_LABEL_2016_2019, YEAR_LABEL_2020_2025]

STATUS_MISSING = "missing"
STATUS_ORIGINAL = "original"
STATUS_CHANGED_WITH_COMMENTS = "changed_w_comments"
STATUS_NOT_RECORDED = "not_recorded_by_insp"
STATUS_CALC_FROM_SHELLROT = "calc_from_shellrot"
STATUS_CALC_FROM_SHELLTHICKNESS = "calc_from_shellthickness"

NOT_RECORDED_SENTINEL = 9.99
ROT_DEPTH_NOT_RECORDED_SENTINELS = {NOT_RECORDED_SENTINEL, 10}
MAX_COMMENT_VALUE_IN = 15
MAX_2020_ROT_DEPTH_IN = 34
MAX_2020_SHELL_WITH_NO_ROT_IN = 18
MAX_2020_SHELL_CIRCUMFERENCE_DIFF_IN = 15
UNKNOWN_SHELL_2020_SENTINEL = 99
RESET_SHELL_VALUES_2013_2015 = {7, 8, 9, 10}
MIN_RESET_SHELL_2013_2015_IN = 20
SHELL_ROT_PATTERN = r"(?:shell\s*rot|shellrot)"

SHELL_AVG_PATTERNS = [
    rf"(?P<num>{NUM})\s*(?:in\s*)?(?:avg|average|ave|av)\s*sh\b",
    rf"(?P<num>{NUM})\s*(?:in\s*)?(?:avg|average|ave|av)\s*shell\b",
    rf"(?:avg|average|ave|av)\s*shell(?:\s+of|\s*is)?\s*(?P<num>{NUM})\s*(?:in)?\b",
    rf"(?P<num>{NUM})\s*(?:in\s*)?average\b(?=[^a-z]{{0,8}}(?:shell\b|$))",
    rf"(?P<num>{NUM})\s*(?:in\s*)?(?:of\s+)?average\s+shell\b",
    rf"(?P<num>{NUM})\s*(?:in\s*)?(?:of\s+)?(?:est|estimated)\s+shell\b(?!\s*rot)",
    rf"(?P<num>{NUM})\s*(?:in\s*)?(?:of\s+)?shell\b(?!\s*rot)(?:\s+remaining|\s+remains)?",
    rf"shell(?:\s+of|\s+is)?\s+(?:a\s+)?(?P<num>{NUM})\s*in\b",
]
SHELL_MIN_PATTERNS = [
    rf"(?P<num>{NUM})\s*(?:in\s*)?(?:min|min\.|minimum)\s*shell\b",
    rf"(?:min|min\.|minimum)\s*shell(?:\s+of|\s*is)?\s*(?P<num>{NUM})\s*(?:in)?\b",
    rf"(?P<num>{NUM})\s*(?:in\s*)?minimum\b(?=[^a-z]{{0,8}}(?:shell\b|$))",
]
SHELL_GENERIC_PATTERNS = [
    rf"(?P<num>{NUM})\s*(?:in\s*)?shell\b(?!\s*rot)",
    rf"shell\b(?!\s*rot)[^0-9]{{0,20}}(?P<num>{NUM})\s*(?:in)?\b",
]
EXPLICIT_SHELL_PATTERNS = [
    rf'(?P<num>{NUM})\s*(?:"|in)?\s*shell\b(?!\s*rot)(?=[^a-z]|$)',
    rf'(?P<num>{NUM})\s*(?:"|in)?\s*(?:avg|average|ave|av)\s*shell\b(?!\s*rot)(?=[^a-z]|$)',
]
SHELL_AUDIT_KEYWORD = re.compile(r"\bshell\b", re.IGNORECASE)
SHELL_ROT_KEYWORD = re.compile(rf"\b{SHELL_ROT_PATTERN}\b", re.IGNORECASE)
ROT_AUDIT_KEYWORD = re.compile(
    r"\b(?:void|pocket|decay|rot|heartrot|hollowheart|shellrot|deep|depth)\b",
    re.IGNORECASE,
)
ROT_DEPTH_AUDIT_KEYWORD = re.compile(
    rf"\b(?:void|pocket|decay\s*pocket|shell\s*decay|deep|depth|{SHELL_ROT_PATTERN})\b",
    re.IGNORECASE,
)
SHELL_THICKNESS_ROT_CONTEXT_KEYWORD = re.compile(
    r"\b(?:heartrot|hollowheart|hh|hr)\b",
    re.IGNORECASE,
)

def default_audit_output_path(output_path: Path) -> Path:
    return default_pipeline_audit_output_path(output_path)


def _empty_audit() -> pd.DataFrame:
    return pd.DataFrame(columns=AUDIT_COLUMNS)


def _has_comment_text(value: object) -> bool:
    if not isinstance(value, str):
        return False
    text = value.strip().lower()
    return bool(text) and text not in {"nan", "none", "null"}


def _audit_rows(
    df: pd.DataFrame,
    mask: pd.Series,
    column_name: str,
    issue_type: str,
) -> pd.DataFrame:
    if not mask.any():
        return _empty_audit()

    audit = pd.DataFrame(
        {
            "stage_name": "shell_thickness_clean",
            "policy_type": "shell_comment_parsing",
            "column_name": column_name,
            "issue_type": issue_type,
            "raw_value": df.loc[mask, "comments"].astype(str),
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


def build_shell_parsing_audit(df: pd.DataFrame) -> pd.DataFrame:
    if "comments" not in df.columns:
        return _empty_audit()

    comments = df["comments"]
    normalized_comments = comments.apply(normalize_comment)
    has_text = comments.apply(_has_comment_text)
    shell_rot_mask = normalized_comments.str.contains(SHELL_ROT_KEYWORD, na=False)
    rot_audit_suppression_mask = (
        df["shell_thickness_from_comments"].notna()
        & normalized_comments.str.contains(SHELL_AUDIT_KEYWORD, na=False)
        & ~normalized_comments.str.contains(ROT_DEPTH_AUDIT_KEYWORD, na=False)
    )

    shell_mask = (
        has_text
        & normalized_comments.str.contains(SHELL_AUDIT_KEYWORD, na=False)
        & ~shell_rot_mask
        & df["shell_thickness_from_comments"].isna()
    )
    rot_mask = (
        has_text
        & normalized_comments.str.contains(ROT_AUDIT_KEYWORD, na=False)
        & df["shell_rot_depth_from_comments"].isna()
        & ~rot_audit_suppression_mask
    )

    audit = pd.concat(
        [
            _audit_rows(
                df,
                shell_mask,
                "shell_thickness_from_comments",
                "shell_keyword_without_parsed_value",
            ),
            _audit_rows(
                df,
                rot_mask,
                "shell_rot_depth_from_comments",
                "rot_keyword_without_parsed_value",
            ),
        ],
        ignore_index=True,
    )
    return audit[AUDIT_COLUMNS] if not audit.empty else _empty_audit()


def write_shell_parsing_audit(df: pd.DataFrame, output_path: Path) -> pd.DataFrame:
    audit = build_shell_parsing_audit(df)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    audit.to_csv(output_path, index=False)
    return audit


def normalize_comment(text):
    if not isinstance(text, str) or not text.strip():
        return ""

    t = text.lower()
    t = t.translate(
        str.maketrans(
            {
                "\u201c": '"',
                "\u201d": '"',
                "\u201e": '"',
                "\u201f": '"',
                "\u2033": '"',
                "\u2036": '"',
                "\u2018": "'",
                "\u2019": "'",
                "\u201a": "'",
                "\u201b": "'",
                "\u2032": "'",
            }
        )
    )

    replacements = {
        "”": '"',
        "“": '"',
        "′": "'",
        "’": "'",
        "‘": "'",
        "â€": '"',
        "â€œ": '"',
        "â€³": '"',
        "â€Ÿ": '"',
        "â€™": "'",
        "â€˜": "'",
        "â€²": "'",
        "depht": "depth",
        "avereage": "average",
        "ground line": "groundline",
        "g/l": "gl",
        "hollow heart": "hollowheart",
        "heart rot": "heartrot",
        "half inch": "1/2 inch",
        "quarter inch": "1/4 inch",
        "three quarter inch": "3/4 inch",
    }

    for old, new in replacements.items():
        t = t.replace(old, new)

    t = re.sub(r"(?<!\d)\.(\d)", r"0.\1", t)
    t = re.sub(r"(?<=\d)\s*'{1,2}\s*(?=(?:avg|average|ave|av|min|shell|sh|est)\b)", " in ", t)
    t = re.sub(r'(?<=\d)\s*(?:\'{1,2}\s*)?"{1,2}', " in", t)
    t = re.sub(r"\bin(?=(?:shell|sh|avg|average|ave|av|min|est))", "in ", t)
    t = re.sub(r"(?<=\d)\s*(?:inches|inch|ins|in\.?)\b", " in", t)
    t = re.sub(r'(\d)(?=(?:inch|inches|ins|in\b|"))', r"\1 ", t)
    t = re.sub(r"(?<=\d)\s*(?:av\.?|ave\.?|avg\.?|average)\b", " avg", t)
    t = re.sub(r"(?<=\d)\s*(?:min\.?|minimum)\b", " min", t)
    t = re.sub(r"\bavg\s+sh\b", "avg shell", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def parse_num(raw):
    raw = raw.strip().lower()

    if raw.startswith("."):
        raw = "0" + raw

    if " " in raw and "/" in raw:
        whole, frac = raw.split()
        num, den = frac.split("/")
        return float(whole) + float(num) / float(den)

    if "/" in raw:
        num, den = raw.split("/")
        return float(num) / float(den)

    return float(raw)


def values_from_matches(matches):
    vals = []
    for match in matches:
        try:
            vals.append(parse_num(match.group("num")))
        except (IndexError, KeyError, ValueError, ZeroDivisionError):
            pass
    return vals


def values_from_patterns(patterns, text):
    vals = []
    for pattern in patterns:
        vals.extend(values_from_matches(re.finditer(pattern, text)))
    return vals


def _shell_thickness_from_rot(circumference, rot_depth):
    return ((circumference / np.pi) - rot_depth) / 2

def _shell_rot_depth_from_thickness(circumference, shell_thickness):
    return (circumference / np.pi) - (2 * shell_thickness)


def _has_recent_rot_context(text: str, start: int, window: int = 45) -> bool:
    left_context = text[max(0, start - window):start]
    left_context = re.split(r"[.;]", left_context)[-1]
    return bool(
        re.search(
            rf"(?:void|pocket|decay|hollowheart|heartrot|{SHELL_ROT_PATTERN})",
            left_context,
        )
    )


def extract_shell_and_rot(comment_text):
    text = normalize_comment(comment_text)
    if not text:
        return pd.Series(
            {
                "shell_thickness_from_comments": np.nan,
                "shell_rot_depth_from_comments": np.nan,
            }
        )

    shell_avg_vals = values_from_patterns(SHELL_AVG_PATTERNS, text)
    shell_min_vals = values_from_patterns(SHELL_MIN_PATTERNS, text)
    shell_generic_vals = values_from_patterns(SHELL_GENERIC_PATTERNS, text)

    if shell_avg_vals:
        shell_val = shell_avg_vals[0]
    else:
        generic_vals = shell_generic_vals.copy()
        if shell_min_vals and generic_vals and math.isclose(
            generic_vals[0], shell_min_vals[0], abs_tol=1e-9
        ):
            later_vals = [
                value
                for value in generic_vals[1:]
                if not math.isclose(value, shell_min_vals[0], abs_tol=1e-9)
            ]
            if later_vals:
                generic_vals = later_vals

        if generic_vals:
            shell_val = generic_vals[0]
        elif shell_min_vals:
            shell_val = shell_min_vals[0]
        else:
            shell_val = np.nan

    if pd.notna(shell_val) and shell_val > MAX_COMMENT_VALUE_IN:
        explicit_shell_vals = values_from_patterns(EXPLICIT_SHELL_PATTERNS, text)
        explicit_shell_vals = [
            value for value in explicit_shell_vals if value <= MAX_COMMENT_VALUE_IN
        ]
        if explicit_shell_vals:
            shell_val = explicit_shell_vals[0]

    rot_vals = []

    for match in re.finditer(
        rf"\b{SHELL_ROT_PATTERN}\b[^0-9.;]{{0,30}}(?P<n1>{NUM})(?!/)\s*(?:to|-)\s*(?P<n2>{NUM})(?!/)\s*in\b\s*(?:deep|depth)?\b(?!\s*(?:in\s*)?shell)",
        text,
    ):
        rot_vals.append(max(parse_num(match.group("n1")), parse_num(match.group("n2"))))

    for match in re.finditer(
        rf"(?P<num>{NUM})(?!/)\s*in\s*\b{SHELL_ROT_PATTERN}\b",
        text,
    ):
        rot_vals.append(parse_num(match.group("num")))

    for match in re.finditer(
        rf"\b{SHELL_ROT_PATTERN}\b[^0-9.;]{{0,30}}(?P<num>{NUM})(?!/)\s*in\b(?!\s*(?:in\s*)?shell)",
        text,
    ):
        rot_vals.append(parse_num(match.group("num")))

    for match in re.finditer(
        rf"(?:void|pocket|decay\s*pocket|enclosed\s*pocket)\b[^.;]{{0,25}}from\s*(?P<n1>{NUM})\s*(?:to|-)\s*(?P<n2>{NUM})\s*in\b",
        text,
    ):
        rot_vals.append(max(parse_num(match.group("n1")), parse_num(match.group("n2"))))

    for match in re.finditer(
        rf"(?P<w>{NUM})\s*(?:in\s*)?(?:wide|w)\s*(?:x|by)\s*(?P<d>{NUM})\s*(?:in\s*)?(?:deep|depth)\b",
        text,
    ):
        rot_vals.append(parse_num(match.group("d")))

    for match in re.finditer(
        rf"(?P<w>{NUM})\s*(?:in\s*)?(?:wide|w)\s+(?P<d>{NUM})\s*(?:in\s*)?(?:deep|depth)\b",
        text,
    ):
        right_context = text[match.end():match.end() + 35]
        if _has_recent_rot_context(text, match.start()) or re.search(
            rf"(?:decay|rot|void|pocket|{SHELL_ROT_PATTERN})",
            right_context,
        ):
            rot_vals.append(parse_num(match.group("d")))

    for match in re.finditer(
        rf"(?P<d>{NUM})\s*(?:in\s*)?(?:deep|depth)\s*(?:x|by)\s*(?P<w>{NUM})\s*(?:in\s*)?(?:wide|w)\b",
        text,
    ):
        if _has_recent_rot_context(text, match.start()):
            rot_vals.append(parse_num(match.group("d")))

    for match in re.finditer(
        rf"(?P<w>{NUM})\s*(?:x|by)\s*(?P<d>{NUM})\s*(?:in\s*)?(?:deep|depth)\b",
        text,
    ):
        rot_vals.append(parse_num(match.group("d")))

    rot_vals.extend(
        values_from_matches(
            re.finditer(
                rf"(?P<num>{NUM})\s*(?:in\s*)?(?:void|pocket|decay\s*pocket|enclosed\s*pocket)\b",
                text,
            )
        )
    )

    for match in re.finditer(
        rf"(?P<shell>{NUM})\s*(?:in\s*)?shell\s*x\s*(?P<num>{NUM})\s*(?:in\s*)?(?:void|pocket)\b",
        text,
    ):
        rot_vals.append(parse_num(match.group("num")))

    for match in re.finditer(rf"(?P<num>{NUM})\s*(?:in\s*)?(?:deep|depth)\b", text):
        if _has_recent_rot_context(text, match.start()):
            rot_vals.append(parse_num(match.group("num")))

    pocket_block = re.search(r"\bpockets?\b(.{0,100})", text)
    if pocket_block:
        block = pocket_block.group(1)
        for match in re.finditer(
            rf"(?P<num>{NUM})\s*(?:in)?\s+with\s+(?:(?:{NUM})\s*(?:in)?\s+)?shell\b",
            block,
        ):
            rot_vals.append(parse_num(match.group("num")))

    rot_val = max(rot_vals) if rot_vals else np.nan

    return pd.Series(
        {
            "shell_thickness_from_comments": shell_val,
            "shell_rot_depth_from_comments": rot_val,
        }
    )


def _parse_comment_shell_values(df: pd.DataFrame) -> pd.DataFrame:
    parsed = df["comments"].apply(extract_shell_and_rot)
    df = pd.concat([df, parsed], axis=1)

    df.loc[
        df["shell_thickness_from_comments"] > MAX_COMMENT_VALUE_IN,
        "shell_thickness_from_comments",
    ] = np.nan
    df.loc[
        df["shell_rot_depth_from_comments"] > MAX_COMMENT_VALUE_IN,
        "shell_rot_depth_from_comments",
    ] = np.nan
    return df


def _initialize_clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    valid = df["shell_rot_depth_from_comments"].notna()

    df["shell_rot_depth_status"] = STATUS_MISSING
    df.loc[df["shell_rot_depth_in"].notna(), "shell_rot_depth_status"] = STATUS_ORIGINAL

    df["shell_rot_depth_in_clean"] = df["shell_rot_depth_in"]
    df.loc[valid, "shell_rot_depth_in_clean"] = df.loc[valid, "shell_rot_depth_from_comments"]
    df.loc[valid, "shell_rot_depth_status"] = STATUS_CHANGED_WITH_COMMENTS

    df["year_bin"] = pd.cut(
        df["year"],
        bins=YEAR_BINS,
        labels=YEAR_LABELS,
    )

    df["shell_thickness_in_clean"] = df["shell_thickness_in"]
    df["shell_thickness_status"] = STATUS_MISSING
    df.loc[df["shell_thickness_in"].notna(), "shell_thickness_status"] = STATUS_ORIGINAL
    return df


def _apply_shell_cleanup_rules(df: pd.DataFrame) -> pd.DataFrame:
    mask_1619 = (
        (df["year_bin"] == YEAR_LABEL_2016_2019)
        & (df["shell_thickness_in"] == NOT_RECORDED_SENTINEL)
        & (df["shell_thickness_from_comments"].notna())
    )

    df.loc[mask_1619, "shell_thickness_in_clean"] = df.loc[
        mask_1619, "shell_thickness_from_comments"
    ]
    df.loc[mask_1619, "shell_thickness_status"] = STATUS_CHANGED_WITH_COMMENTS

    df.loc[
        df["shell_rot_depth_in_clean"].isin(ROT_DEPTH_NOT_RECORDED_SENTINELS),
        "shell_rot_depth_status",
    ] = STATUS_NOT_RECORDED

    df.loc[
        df["shell_rot_depth_in_clean"].isin(ROT_DEPTH_NOT_RECORDED_SENTINELS),
        "shell_rot_depth_in_clean",
    ] = np.nan

    zero_rot_mask = df["shell_rot_depth_in_clean"] == 0
    df.loc[zero_rot_mask, "shell_rot_depth_in_clean"] = np.nan
    df.loc[zero_rot_mask, "shell_rot_depth_status"] = STATUS_NOT_RECORDED

    mask_1 = (
        (df["year_bin"] == YEAR_LABEL_2016_2019)
        & (df["shell_rot_depth_in_clean"] > 0)
        & (df["shell_thickness_in_clean"] == NOT_RECORDED_SENTINEL)
    )
    df.loc[mask_1, "shell_thickness_in_clean"] = _shell_thickness_from_rot(
        df.loc[mask_1, "groundline_circumference_in"],
        df.loc[mask_1, "shell_rot_depth_in_clean"],
    )
    df.loc[mask_1, "shell_thickness_status"] = STATUS_CALC_FROM_SHELLROT

    mask_big_1619 = (
        (df["year_bin"] == YEAR_LABEL_2016_2019)
        & (df["shell_thickness_in_clean"] == NOT_RECORDED_SENTINEL)
    )
    df.loc[mask_big_1619, "shell_thickness_in_clean"] = np.nan
    df.loc[mask_big_1619, "shell_thickness_status"] = STATUS_NOT_RECORDED

    mask_1315 = (
        (df["year_bin"] == YEAR_LABEL_2013_2015)
        & (
            (df["shell_thickness_in_clean"] == 0)
            | (df["shell_thickness_in_clean"] >= 7)
        )
        & (df["shell_thickness_from_comments"].notna())
        & (df["comment_rotten_zero_shell_butt"] == False)
    )
    df.loc[mask_1315, "shell_thickness_in_clean"] = df.loc[
        mask_1315, "shell_thickness_from_comments"
    ]
    df.loc[mask_1315, "shell_thickness_status"] = STATUS_CHANGED_WITH_COMMENTS

    mask_1315_shellrot = (
        (df["year_bin"] == YEAR_LABEL_2013_2015)
        & (
            (df["shell_thickness_in_clean"] == 0)
            | (df["shell_thickness_in_clean"] >= 7)
        )
        & (df["shell_rot_depth_in_clean"] > 0)
        & (df["comment_rotten_zero_shell_butt"] == False)
        & (df["shell_thickness_from_comments"].isna())
    )
    df.loc[mask_1315_shellrot, "shell_thickness_in_clean"] = _shell_thickness_from_rot(
        df.loc[mask_1315_shellrot, "groundline_circumference_in"],
        df.loc[mask_1315_shellrot, "shell_rot_depth_in_clean"],
    )
    df.loc[mask_1315_shellrot, "shell_thickness_status"] = STATUS_CALC_FROM_SHELLROT

    mask_big_1315 = (
        (df["year_bin"] == YEAR_LABEL_2013_2015)
        & (
            df["shell_thickness_in_clean"].isin(RESET_SHELL_VALUES_2013_2015)
            | (df["shell_thickness_in_clean"] >= MIN_RESET_SHELL_2013_2015_IN)
        )
    )
    df.loc[mask_big_1315, "shell_thickness_in_clean"] = np.nan
    df.loc[mask_big_1315, "shell_thickness_status"] = STATUS_NOT_RECORDED

    mask3 = (
        (df["year_bin"] == YEAR_LABEL_2020_2025)
        & (df["shell_thickness_from_comments"].notna())
    )
    df.loc[mask3, "shell_thickness_in_clean"] = df.loc[mask3, "shell_thickness_from_comments"]
    df.loc[mask3, "shell_thickness_status"] = STATUS_CHANGED_WITH_COMMENTS

    mask4 = (
        (df["year_bin"] == YEAR_LABEL_2020_2025)
        & (df["shell_rot_depth_in_clean"] > MAX_2020_ROT_DEPTH_IN)
    )
    df.loc[mask4, "shell_thickness_in_clean"] = np.nan
    df.loc[mask4, "shell_rot_depth_in_clean"] = np.nan
    df.loc[mask4, "shell_thickness_status"] = STATUS_NOT_RECORDED
    df.loc[mask4, "shell_rot_depth_status"] = STATUS_NOT_RECORDED

    mask5 = (
        (df["year_bin"] == YEAR_LABEL_2020_2025)
        & (df["shell_rot_depth_in_clean"] > 0)
        & (
            (
                (df["shell_thickness_in_clean"] - df["groundline_circumference_in"])
                .abs()
                .le(MAX_2020_SHELL_CIRCUMFERENCE_DIFF_IN)
            )
            | (df["shell_thickness_in_clean"] >= UNKNOWN_SHELL_2020_SENTINEL)
        )
    )
    df.loc[mask5, "shell_thickness_in_clean"] = _shell_thickness_from_rot(
        df.loc[mask5, "groundline_circumference_in"],
        df.loc[mask5, "shell_rot_depth_in_clean"],
    )
    df.loc[mask5, "shell_thickness_status"] = STATUS_CALC_FROM_SHELLROT

    mask6 = (
        (df["year_bin"] == YEAR_LABEL_2020_2025)
        & (df["shell_thickness_in_clean"] >= MAX_2020_SHELL_WITH_NO_ROT_IN)
        & (
            (df["shell_rot_depth_in_clean"] == 0)
            | (df["shell_rot_depth_in_clean"].isna())
        )
    )
    df.loc[mask6, "shell_thickness_in_clean"] = np.nan
    df.loc[mask6, "shell_thickness_status"] = STATUS_NOT_RECORDED

    rot_from_shell_mask = (
        df["shell_rot_depth_in_clean"].isna()
        & df["groundline_circumference_in"].notna()
        & (
            (
                df["shell_thickness_in_clean"].notna()
                & (df["shell_thickness_in_clean"] > 0)
            )
            | (
                (df["shell_thickness_in_clean"] == 0)
                & (df["comment_rotten_zero_shell_butt"] == True)
            )
        )
    )

    df.loc[rot_from_shell_mask , "shell_rot_depth_in_clean"] = _shell_rot_depth_from_thickness(
        df['groundline_circumference_in'],
        df['shell_thickness_in_clean']
    )
    df.loc[rot_from_shell_mask , "shell_rot_depth_status"] = STATUS_CALC_FROM_SHELLTHICKNESS

    negative_rot_mask = df["shell_rot_depth_in_clean"] < 0
    df.loc[negative_rot_mask, "shell_thickness_in_clean"] = np.nan
    df.loc[negative_rot_mask, "shell_thickness_status"] = STATUS_NOT_RECORDED
    df.loc[negative_rot_mask, "shell_rot_depth_status"] = STATUS_NOT_RECORDED
    df.loc[negative_rot_mask, "shell_rot_depth_in_clean"] = np.nan

    mask8 = (
        (df["shell_thickness_in_clean"] == 0)
        & (df["comment_rotten_zero_shell_butt"] == False)
        & (df["shell_rot_depth_in_clean"].isna())
    )
    df.loc[mask8, "shell_thickness_in_clean"] = np.nan
    df.loc[mask8, "shell_thickness_status"] = STATUS_NOT_RECORDED
    df.loc[mask8, "shell_rot_depth_in_clean"] = np.nan
    df.loc[mask8, "shell_rot_depth_status"] = STATUS_NOT_RECORDED

    mask9 = (
        (df["shell_thickness_in_clean"].isna())
        & (df['shell_rot_depth_in_clean'] > 0)
        & (df["groundline_circumference_in"].notna())        
    )

    df.loc[mask9, "shell_thickness_in_clean"] = _shell_thickness_from_rot(
        df.loc[mask9, "groundline_circumference_in"],
        df.loc[mask9, "shell_rot_depth_in_clean"],
    )
    df.loc[mask9, "shell_thickness_status"] = STATUS_CALC_FROM_SHELLROT

    return df

def run(
    input_path: Path = DEFAULT_INPUT,
    output_path: Path = DEFAULT_OUTPUT,
    audit_output_path: Path | None = None,
) -> pd.DataFrame:
    df = pd.read_csv(input_path, low_memory=False)
    audit_output_path = audit_output_path or default_audit_output_path(output_path)
    df = _parse_comment_shell_values(df)
    write_shell_parsing_audit(df, audit_output_path)
    df = _initialize_clean_columns(df)
    df = _apply_shell_cleanup_rules(df)
    df = df.drop(
        columns=["year_bin", "shell_thickness_from_comments", "shell_rot_depth_from_comments"]
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Clean shell thickness and shell rot depth using comments and rule-based reconciliation."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--audit-output", type=Path, default=None)
    args = parser.parse_args()

    result = run(
        input_path=args.input,
        output_path=args.output,
        audit_output_path=args.audit_output,
    )
    print(f"wrote {len(result):,} rows to {args.output}")


if __name__ == "__main__":
    main()
