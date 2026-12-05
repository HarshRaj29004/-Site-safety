#!/usr/bin/env python3
"""Create a leakage-free, reproducible annotation test set from an OSHA CSV."""

import argparse
import csv
import re
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import pandas as pd


ANNOTATION_FIELDS = (
    "primary_cause",
    "work_activity",
    "equipment_involved",
    "missing_control",
)
ID_CANDIDATES = (
    "recordid",
    "id",
    "upa",
    "oshaid",
    "inspectionid",
    "inspection",
    "summarynr",
)
NARRATIVE_CANDIDATES = (
    "finalnarrative",
    "eventdescription",
    "narrative",
    "accidentnarrative",
    "incidentdescription",
    "description",
    "abstract",
    "summary",
)
CONSTRUCTION_CANDIDATES = (
    "primarynaics",
    "naics",
    "naicscode",
    "industrydescription",
    "industrysector",
    "industry",
    "sector",
)
ENCODINGS_TO_TRY = ("utf-8-sig", "cp1252", "latin-1")


def normalize_column_name(value: str) -> str:
    """Normalize a column header to lowercase alphanumeric characters."""
    return re.sub(r"[^a-z0-9]", "", value.lower())


def resolve_column(
    headers: Sequence[str],
    requested: Optional[str],
    candidates: Sequence[str],
    role: str,
) -> str:
    """Resolve a column name from an explicit request or candidate priority list."""
    normalized = {normalize_column_name(header): header for header in headers}
    if requested:
        key = normalize_column_name(requested)
        if key not in normalized:
            raise ValueError(
                f"{role} column {requested!r} was not found. "
                f"Available columns: {', '.join(headers)}"
            )
        return normalized[key]

    for candidate in candidates:
        if candidate in normalized:
            return normalized[candidate]
    raise ValueError(
        f"Could not identify the {role} column. Specify it with --{role.replace(' ', '-')}-column. "
        f"Available columns: {', '.join(headers)}"
    )


def _detect_encoding_and_headers(path: Path) -> Tuple[str, List[str]]:
    """Read and validate CSV headers using memory-safe encoding detection."""
    last_error: Optional[Exception] = None
    for encoding in ENCODINGS_TO_TRY:
        try:
            with path.open("r", encoding=encoding, newline="") as source:
                reader = csv.reader(source)
                raw_headers = next(reader, None)
            if not raw_headers:
                raise ValueError("The input CSV must have a header row.")
            headers = [header.strip() for header in raw_headers]
            if any(not header for header in headers):
                raise ValueError("The input CSV contains an empty column name.")
            if len(set(headers)) != len(headers):
                raise ValueError("The input CSV contains duplicate column names.")
            return encoding, headers
        except UnicodeDecodeError as error:
            last_error = error
            continue
    raise ValueError(f"Could not decode {path} with supported encodings.") from last_error


def is_construction_record(value: str, column: str, pattern: Optional[str]) -> bool:
    """Determine whether an industry/NAICS/SIC cell represents construction work."""
    if pattern:
        return re.search(pattern, value, flags=re.IGNORECASE) is not None

    name = normalize_column_name(column)
    if "naics" in name:
        return re.match(r"^\s*23(?:\D|\d|$)", value) is not None
    if "sic" in name:
        code = re.sub(r"\D", "", value)
        return code in {"15", "16", "17"} or code.startswith(("15", "16", "17"))
    if re.search(r"\bnon[\s-]*construction\b", value, flags=re.IGNORECASE):
        return False
    return re.search(r"\bconstruction\b", value, flags=re.IGNORECASE) is not None


def find_construction_column(headers: Sequence[str]) -> Optional[str]:
    """Auto-detect a NAICS, SIC, or industry text column if present."""
    normalized = {normalize_column_name(header): header for header in headers}
    for name, header in normalized.items():
        if (
            "naics" in name
            or name == "sic"
            or name.startswith("sic")
            or name.endswith("sic")
            or "siccode" in name
        ):
            return header
    for candidate in CONSTRUCTION_CANDIDATES:
        if candidate in normalized:
            return normalized[candidate]
    return None


def _read_selected_rows_chunked(
    path: Path,
    encoding: str,
    raw_headers: Sequence[str],
    selected_indices: set,
    chunksize: int = 10_000,
) -> pd.DataFrame:
    """Stream full-width CSV chunks to collect only the sampled row indices."""
    collected = []
    for chunk in pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False,
        low_memory=False,
        chunksize=chunksize,
        encoding=encoding,
    ):
        chunk.columns = [col.strip() for col in chunk.columns]
        matched = chunk.loc[chunk.index.isin(selected_indices)]
        if not matched.empty:
            collected.append(matched)
    if not collected:
        return pd.DataFrame(columns=list(raw_headers))
    full_df = pd.concat(collected, axis=0).sort_index()
    for col in full_df.columns:
        full_df[col] = full_df[col].str.strip()
    return full_df


def prepare_dataset(
    input_path: Path,
    output_dir: Path,
    annotations_dir: Optional[Path] = None,
    id_column: Optional[str] = None,
    narrative_column: Optional[str] = None,
    construction_column: Optional[str] = None,
    construction_pattern: Optional[str] = None,
    test_size: int = 150,
    overlap_size: Optional[int] = None,
    random_state: int = 42,
) -> Tuple[Path, Path, Path, Path]:
    """Filter construction incidents, sample test records, and strip coded fields.

    Returns (test_path, hidden_codes_path, annotator_1_path, annotator_2_path).
    """
    if test_size < 1:
        raise ValueError("--test-size must be a positive integer.")
    if overlap_size is not None and (overlap_size < 1 or overlap_size > test_size):
        raise ValueError("--overlap-size must be between 1 and --test-size.")
    if construction_pattern:
        re.compile(construction_pattern)

    resolved_overlap = min(50, test_size) if overlap_size is None else overlap_size
    if annotations_dir is None:
        annotations_dir = (
            output_dir.parent / "annotations"
            if output_dir.name == "processed"
            else output_dir / "annotations"
        )

    encoding, headers = _detect_encoding_and_headers(input_path)
    id_field = resolve_column(headers, id_column, ID_CANDIDATES, "record ID")
    narrative_field = resolve_column(headers, narrative_column, NARRATIVE_CANDIDATES, "narrative")
    if id_field == narrative_field:
        raise ValueError("The record ID and narrative columns must be different.")

    selected_construction_column = construction_column or find_construction_column(headers)
    use_cols = [id_field, narrative_field]
    if selected_construction_column:
        selected_construction_column = resolve_column(
            headers, selected_construction_column, (), "construction filter"
        )
        if selected_construction_column not in use_cols:
            use_cols.append(selected_construction_column)
    elif construction_pattern:
        raise ValueError("--construction-pattern requires --construction-column.")
    else:
        print(
            "Warning: no industry/NAICS column was identified; no construction filter was applied.",
            file=sys.stderr,
        )

    # Low-memory pass: load only the identifier, narrative, and filter columns as strings.
    df = pd.read_csv(
        input_path,
        usecols=use_cols,
        dtype=str,
        keep_default_na=False,
        low_memory=False,
        encoding=encoding,
    )
    df.columns = [col.strip() for col in df.columns]
    for col in df.columns:
        df[col] = df[col].str.strip()

    df = df.loc[(df != "").any(axis=1)]

    if selected_construction_column:
        mask = df[selected_construction_column].apply(
            lambda val: is_construction_record(val, selected_construction_column, construction_pattern)
        )
        df = df.loc[mask]

    if (df[id_field] == "").any():
        raise ValueError("A filtered dataset row has a blank record ID.")

    blank_narratives = df[narrative_field] == ""
    if blank_narratives.any():
        dropped = int(blank_narratives.sum())
        print(
            f"Warning: dropped {dropped} filtered record(s) with blank narratives.",
            file=sys.stderr,
        )
        df = df.loc[~blank_narratives]

    if not df[id_field].is_unique:
        raise ValueError("Record IDs must be unique after filtering.")
    if len(df) < test_size:
        raise ValueError(
            f"Only {len(df)} records remain after filtering; cannot select {test_size}. "
            "Use --test-size or review the construction filter."
        )

    sampled_meta = df.sample(n=test_size, random_state=random_state).sort_index()
    selected_indices = set(sampled_meta.index.tolist())
    full_selected = _read_selected_rows_chunked(input_path, encoding, headers, selected_indices)

    public_df = pd.DataFrame(
        {
            "Record_ID": full_selected[id_field].values,
            "narrative": full_selected[narrative_field].values,
        }
    )

    hidden_columns = [header for header in headers if header not in {id_field, narrative_field}]
    hidden_df = pd.concat(
        [
            pd.Series(full_selected[id_field].values, name="Record_ID"),
            full_selected[hidden_columns].reset_index(drop=True),
        ],
        axis=1,
    )

    annotator_1_df = public_df.copy()
    for field in ANNOTATION_FIELDS:
        annotator_1_df[field] = ""

    annotator_2_df = annotator_1_df.sample(n=resolved_overlap, random_state=random_state).sort_index()

    # Ensure no coded source columns appear in test or annotation outputs.
    leaked_public = set(public_df.columns) & set(hidden_columns)
    leaked_ann = set(annotator_1_df.columns) & set(hidden_columns)
    if leaked_public or leaked_ann:
        raise AssertionError(
            f"Unexpected coded columns in public/annotation outputs: {leaked_public | leaked_ann}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    annotations_dir.mkdir(parents=True, exist_ok=True)

    test_path = output_dir / f"test_{test_size}.csv"
    hidden_path = output_dir / f"test_{test_size}_hidden_codes.csv"
    annotator_1_path = annotations_dir / f"annotator_1_{test_size}.csv"
    annotator_2_path = annotations_dir / f"annotator_2_{resolved_overlap}.csv"

    public_df.to_csv(test_path, index=False, encoding="utf-8")
    hidden_df.to_csv(hidden_path, index=False, encoding="utf-8")
    annotator_1_df.to_csv(annotator_1_path, index=False, encoding="utf-8")
    annotator_2_df.to_csv(annotator_2_path, index=False, encoding="utf-8")
    return test_path, hidden_path, annotator_1_path, annotator_2_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_csv", type=Path, help="Path to the Kaggle OSHA source CSV.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument(
        "--annotations-dir",
        type=Path,
        default=None,
        help="Output directory for annotator CSVs (defaults to data/annotations).",
    )
    parser.add_argument("--id-column", help="Source record-ID column; auto-detected if omitted.")
    parser.add_argument("--narrative-column", help="Source narrative column; auto-detected if omitted.")
    parser.add_argument(
        "--construction-column",
        help="Industry/NAICS column to filter (auto-detected when possible; omit to keep all rows if unavailable).",
    )
    parser.add_argument(
        "--construction-pattern",
        help="Optional case-insensitive regex that identifies construction rows in --construction-column.",
    )
    parser.add_argument("--test-size", type=int, default=150)
    parser.add_argument(
        "--overlap-size",
        type=int,
        default=None,
        help="Overlap subset size for annotator_2 CSV (defaults to min(50, test_size)).",
    )
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    try:
        paths = prepare_dataset(
            args.input_csv,
            args.output_dir,
            annotations_dir=args.annotations_dir,
            id_column=args.id_column,
            narrative_column=args.narrative_column,
            construction_column=args.construction_column,
            construction_pattern=args.construction_pattern,
            test_size=args.test_size,
            overlap_size=args.overlap_size,
            random_state=args.random_state,
        )
    except (OSError, ValueError, re.error) as error:
        parser.error(str(error))
    print("Created:")
    for path in paths:
        print(f"  {path}")


if __name__ == "__main__":
    main()
