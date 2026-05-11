from __future__ import annotations

import argparse
import logging
import re
import warnings
from pathlib import Path

import pandas as pd
from rapidfuzz import fuzz, process

from src.pole_inspection.utils.policy_helpers import (
    default_pipeline_audit_output_path,
    load_policies,
    make_safe_colname,
    strip_dot_zero,
)


warnings.filterwarnings("ignore", module="openpyxl")

LOG_PATH = Path("logs/extract_pipeline.log")
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_PATH, encoding="utf-8"),
    ],
)
log = logging.getLogger(__name__)


POLICIES = load_policies()
EXTRACTION_POLICIES = POLICIES["extraction"]
INPUT_POLICIES = POLICIES["input"]
COLUMN_ALIASES: dict[str, list[str]] = EXTRACTION_POLICIES["column_aliases"]

_ALIAS_TO_CANONICAL: dict[str, str] = {
    alias: canonical
    for canonical, aliases in COLUMN_ALIASES.items()
    for alias in aliases
}
_CANONICAL_NAMES: list[str] = list(COLUMN_ALIASES.keys())

FUZZY_THRESHOLD = EXTRACTION_POLICIES.get("fuzzy_threshold", 85)
DEFAULT_ROOT = Path(r"data/raw/Pole Project Seattle U")
DEFAULT_OUTPUT_CSV = Path("data/processed/1_extracted_normalized.csv")
FAILED_FILES_NAME = "failed_files.csv"
FAILURE_RATE_THRESHOLD = EXTRACTION_POLICIES.get("failure_rate_threshold", 0.10)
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

_fuzzy_logged: set[str] = set()
_unrecognized_logged: set[str] = set()


def norm_col(c: str) -> str:
    return str(c).strip().lower().replace("\n", " ")


_SUFFIX_RE = re.compile(r"\.\d+$")


def default_audit_output_path(output_csv: Path) -> Path:
    return default_pipeline_audit_output_path(output_csv)


def _empty_audit() -> pd.DataFrame:
    return pd.DataFrame(columns=AUDIT_COLUMNS)


def _append_audit_event(
    audit_events: list[dict],
    policy_type: str,
    column_name: str,
    issue_type: str,
    raw_value: object,
    mapped_value: object = "",
    example_source_file: object = "",
    example_source_sheet: object = "",
) -> None:
    audit_events.append(
        {
            "stage_name": "extraction",
            "policy_type": policy_type,
            "column_name": column_name,
            "issue_type": issue_type,
            "raw_value": str(raw_value),
            "mapped_value": str(mapped_value),
            "example_source_file": str(example_source_file),
            "example_source_sheet": str(example_source_sheet),
        }
    )


def write_extraction_audit(audit_events: list[dict], output_path: Path) -> pd.DataFrame:
    if not audit_events:
        audit = _empty_audit()
    else:
        audit = pd.DataFrame(audit_events)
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
            .sort_values(["policy_type", "issue_type", "count"], ascending=[True, True, False])
        )
        audit = audit[AUDIT_COLUMNS]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    audit.to_csv(output_path, index=False)
    return audit


def classify_col_name(raw: str) -> tuple[str, str, float | None]:
    s = norm_col(raw)
    s = re.sub(r"\s+", " ", s).strip()
    s = _SUFFIX_RE.sub("", s)

    if s in _ALIAS_TO_CANONICAL:
        return _ALIAS_TO_CANONICAL[s], "exact", None

    match, score, _ = process.extractOne(
        s, _CANONICAL_NAMES, scorer=fuzz.token_sort_ratio
    )
    if score >= FUZZY_THRESHOLD:
        if s not in _fuzzy_logged:
            log.info(f"  Fuzzy match : '{raw}' -> '{match}' (score {score:.1f})")
            _fuzzy_logged.add(s)
        return match, "fuzzy_column_match", score

    if not s.startswith("unnamed"):
        if s not in _unrecognized_logged:
            log.warning(
                f"  Unrecognized column: '{raw}' (best fuzzy='{match}', score={score:.1f})"
            )
            _unrecognized_logged.add(s)
    return s, "unrecognized_column", score


def standardize_col_name(raw: str) -> str:
    standardized, _, _ = classify_col_name(raw)
    return standardized


def resolve_duplicates(df: pd.DataFrame, file_name=None, sheet_name=None) -> pd.DataFrame:
    if not df.columns.duplicated().any():
        return df

    keep_mask = []
    new_cols = []
    seen: dict = {}

    for c in df.columns:
        count = seen.get(c, 0)

        if (
            file_name == "Plaza 1 Mi-Tech Results.xlsx"
            and c in {"physical damage", "woodpecker damage"}
        ):
            keep_mask.append(count == 1)
            if count == 1:
                new_cols.append(c)
            seen[c] = count + 1
            continue

        if c == "comments":
            if count == 0:
                keep_mask.append(True)
                new_cols.append("comments")
            elif count == 1:
                keep_mask.append(True)
                new_cols.append("comments 2")
            else:
                keep_mask.append(False)
        else:
            keep_mask.append(count == 0)
            if count == 0:
                new_cols.append(c)
        seen[c] = count + 1

    df = df.loc[:, keep_mask]
    df.columns = new_cols
    return df


def merge_all_comments_columns(
    df: pd.DataFrame,
    out: str = "comments",
    sep: str = " | ",
) -> pd.DataFrame:
    main_cols = df.loc[:, df.columns == out]
    continuation_cols = pd.DataFrame(index=df.index)
    drop_labels = [out]

    if out == "comments":
        continuation_cols = df.loc[:, df.columns == "comments 2"]
        drop_labels.append("comments 2")

    if main_cols.shape[1] == 0 and continuation_cols.shape[1] == 0:
        return df
    if (
        main_cols.shape[1] == 1
        and continuation_cols.shape[1] == 0
        and list(main_cols.columns) == [out]
    ):
        return df

    if main_cols.shape[1] > 1:
        normalized_main = main_cols.astype("string").replace(r"^\s*$", pd.NA, regex=True)
        merged = normalized_main.apply(
            lambda row: sep.join([str(x).strip() for x in row if pd.notna(x)]),
            axis=1,
        ).replace("", pd.NA)
    elif main_cols.shape[1] == 1:
        merged = main_cols.iloc[:, 0].astype("string")
    else:
        merged = pd.Series(pd.NA, index=df.index, dtype="string")

    if continuation_cols.shape[1] > 0:
        normalized_continuation = continuation_cols.astype("string").replace(
            r"^\s*$", pd.NA, regex=True
        )
        continuation = normalized_continuation.apply(
            lambda row: "".join([str(x) for x in row if pd.notna(x)]),
            axis=1,
        ).replace("", pd.NA)

        has_continuation = continuation.notna()
        has_base = merged.notna()
        merged = merged.copy()
        merged.loc[has_base & has_continuation] = (
            merged.loc[has_base & has_continuation]
            + continuation.loc[has_base & has_continuation]
        )
        merged.loc[~has_base & has_continuation] = continuation.loc[
            ~has_base & has_continuation
        ]

    df = df.loc[:, ~df.columns.isin(drop_labels)].copy()
    df[out] = merged
    return df


def extract_year_from_path(p):
    parts = Path(str(p)).parts

    for part in parts:
        match = re.match(r"^((?:19|20)\d{2})\s+Results by Circuit$", part, re.IGNORECASE)
        if match:
            return int(match.group(1))

    for part in parts:
        match = re.search(r"(?:19|20)\d{2}", part)
        if match:
            return int(match.group())

    log.warning(f"  No year found in path: {p}")
    return pd.NA


def apply_structural_cleanup(df: pd.DataFrame) -> pd.DataFrame:
    if INPUT_POLICIES.get("drop_all_na_columns", True):
        df = df.dropna(axis=1, how="all")
    if INPUT_POLICIES.get("drop_all_na_rows", True):
        df = df.dropna(axis=0, how="all")
    if INPUT_POLICIES.get("drop_duplicates", True):
        df = df.drop_duplicates()

    drop_columns = INPUT_POLICIES.get("drop_columns", [])
    return df.drop(columns=[column for column in drop_columns if column in df.columns])


def normalize_values(df: pd.DataFrame) -> pd.DataFrame:
    exclude_columns = set(EXTRACTION_POLICIES.get("exclude_value_normalization_columns", []))
    normalized = df.copy()
    columns = normalized.columns.difference(exclude_columns)
    normalized[columns] = normalized[columns].apply(lambda s: s.astype(str).str.lower().str.strip())
    normalized = normalized.map(strip_dot_zero)
    return normalized.map(lambda x: pd.NA if x in {"nan", "<na>", "nat"} else x)


def apply_safe_column_names(df: pd.DataFrame) -> pd.DataFrame:
    renamed = df.copy()
    renamed.columns = [make_safe_colname(column) for column in renamed.columns]
    return renamed


def validate(df: pd.DataFrame) -> None:
    if len(df) == 0:
        raise ValueError("Merged dataframe is empty - nothing to write.")

    for col in ("source_file", "source_sheet", "year"):
        if col not in df.columns:
            raise ValueError(f"Missing required provenance column: '{col}'")

    if "pole #" in df.columns:
        null_rate = df["pole #"].isna().mean()
        if null_rate > 0.5:
            log.warning(f"'pole #' is {null_rate:.0%} null - possible upstream parsing issue.")

    log.info(
        f"Validation passed - {len(df)} rows, {df.shape[1]} cols, "
        f"{df.isna().mean().mean():.1%} overall null rate."
    )


def run(
    root: Path = DEFAULT_ROOT,
    output_csv: Path = DEFAULT_OUTPUT_CSV,
    audit_output_path: Path | None = None,
) -> pd.DataFrame:
    audit_output_path = audit_output_path or default_audit_output_path(output_csv)
    failed_files_csv = output_csv.with_name(FAILED_FILES_NAME)
    dfs: list[pd.DataFrame] = []
    failed: list[dict] = []
    audit_events: list[dict] = []
    excel_exts = set(EXTRACTION_POLICIES.get("excel_extensions", [".xlsx", ".xls"]))

    log.info(f"Starting v2 extraction from: {root}")

    for f in root.rglob("*"):
        if not f.is_file():
            continue
        if f.suffix.lower() not in excel_exts:
            continue
        if f.name.startswith("~$"):
            continue
        if "results" not in f.name.lower():
            continue

        engine = "openpyxl" if f.suffix.lower() == ".xlsx" else "xlrd"
        log.info(f"Processing: {f.name}")

        try:
            xls = pd.ExcelFile(f, engine=engine)
        except Exception as e:
            log.warning(f"Could not open workbook {f.name}: {e}")
            _append_audit_event(
                audit_events,
                "file_reading",
                "source_file",
                "file_open_failed",
                f"{type(e).__name__}: {e}",
                "",
                f,
                "",
            )
            failed.append(
                {
                    "level": "file",
                    "file": str(f),
                    "file_name": f.name,
                    "sheet": None,
                    "ext": f.suffix.lower(),
                    "engine": engine,
                    "error_type": type(e).__name__,
                    "error": str(e),
                }
            )
            continue

        if not xls.sheet_names:
            log.warning(f"Workbook has no sheets: {f.name}")
            xls.close()
            _append_audit_event(
                audit_events,
                "file_reading",
                "source_file",
                "file_open_failed",
                "NoSheetsError: Workbook has no sheets",
                "",
                f,
                "",
            )
            failed.append(
                {
                    "level": "file",
                    "file": str(f),
                    "file_name": f.name,
                    "sheet": None,
                    "ext": f.suffix.lower(),
                    "engine": engine,
                    "error_type": "NoSheetsError",
                    "error": "Workbook has no sheets",
                }
            )
            continue

        sheet = xls.sheet_names[0]

        try:
            df = pd.read_excel(xls, sheet_name=sheet)

            rename_map: dict = {}
            for c in df.columns:
                c_flat = str(c).strip().lower().replace("\n", " ")
                if c_flat.startswith("unnamed"):
                    continue
                if c_flat.startswith("1300044"):
                    continue
                if "log winshuttle" in c_flat:
                    continue
                if c_flat.startswith("mdsi dispatch"):
                    continue

                new, mapping_status, _ = classify_col_name(c)
                if mapping_status == "fuzzy_column_match":
                    _append_audit_event(
                        audit_events,
                        "column_mapping",
                        str(c),
                        "fuzzy_column_match",
                        c,
                        new,
                        f.relative_to(root),
                        sheet,
                    )
                elif mapping_status == "unrecognized_column" and new not in _ALIAS_TO_CANONICAL.values():
                    _append_audit_event(
                        audit_events,
                        "column_mapping",
                        str(c),
                        "unrecognized_column",
                        c,
                        "skipped",
                        f.relative_to(root),
                        sheet,
                    )
                if new not in _ALIAS_TO_CANONICAL.values():
                    continue
                rename_map[c] = new

            df = df.rename(columns=rename_map)
            df = resolve_duplicates(df, f.name, sheet)
            df = merge_all_comments_columns(df, out="comments", sep=" | ")

            keep = []
            seen: set = set()
            for v in rename_map.values():
                if v in df.columns and v not in seen:
                    keep.append(v)
                    seen.add(v)

            df = df.loc[:, keep]

            dupes = df.columns[df.columns.duplicated()].tolist()
            if dupes:
                raise ValueError(f"Duplicate columns remain in {f.name}: {dupes}")

            df["source_file"] = str(f.relative_to(root))
            df["source_sheet"] = sheet
            df["year"] = extract_year_from_path(f)

            dfs.append(df)
            log.info(f"  OK - {len(df)} rows, {df.shape[1]} cols.")

        except Exception as e:
            log.warning(f"Failed to parse sheet '{sheet}' in {f.name}: {e}")
            _append_audit_event(
                audit_events,
                "file_reading",
                "source_file",
                "sheet_parse_failed",
                f"{type(e).__name__}: {e}",
                "",
                f.relative_to(root),
                sheet,
            )
            failed.append(
                {
                    "level": "sheet",
                    "file": str(f),
                    "file_name": f.name,
                    "sheet": sheet,
                    "ext": f.suffix.lower(),
                    "engine": engine,
                    "error_type": type(e).__name__,
                    "error": str(e),
                }
            )
            continue
        finally:
            xls.close()

    total_attempted = len(dfs) + len(failed)
    failure_rate = len(failed) / max(total_attempted, 1)

    if failed:
        failed_df = pd.DataFrame(failed)
        failed_files_csv.parent.mkdir(parents=True, exist_ok=True)
        failed_df.to_csv(failed_files_csv, index=False)
        log.warning(f"{len(failed)} file(s) failed - details written to {failed_files_csv}")

    write_extraction_audit(audit_events, audit_output_path)

    if failure_rate > FAILURE_RATE_THRESHOLD:
        raise RuntimeError(
            f"Failure rate {failure_rate:.0%} exceeds threshold "
            f"({FAILURE_RATE_THRESHOLD:.0%}). Aborting. "
            f"Check {failed_files_csv} for details."
        )

    if not dfs:
        raise RuntimeError(
            "No dataframes collected - aborting write to avoid creating an empty output "
            f"file. Check source directory and {failed_files_csv}."
        )

    all_cols = sorted(set().union(*(d.columns for d in dfs)))
    dfs = [d.reindex(columns=all_cols) for d in dfs]
    merged = pd.concat(dfs, ignore_index=True)
    merged = apply_structural_cleanup(merged)
    if EXTRACTION_POLICIES.get("normalize_values", True):
        merged = normalize_values(merged)
    if EXTRACTION_POLICIES.get("safe_column_names", True):
        merged = apply_safe_column_names(merged)

    log.info(f"Merged: {len(merged)} rows, {merged.shape[1]} cols from {len(dfs)} workbook(s).")

    validate(merged)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(output_csv, index=False)
    nrows_written = len(merged)

    log.info("Pipeline complete.")
    log.info(
        f"  Files processed : {len(dfs)}"
        f" | Files failed : {len(failed)}"
        f" | Rows written : {nrows_written}"
    )
    log.info(f"  Output file     : {output_csv}")
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract and standardize the first worksheet from pole inspection workbooks."
    )
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--audit-output", type=Path, default=None)
    args = parser.parse_args()

    result = run(root=args.root, output_csv=args.output, audit_output_path=args.audit_output)
    print(f"wrote {len(result):,} rows to {args.output}")


if __name__ == "__main__":
    main()
