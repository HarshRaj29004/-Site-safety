#!/usr/bin/env python3
"""Create a leakage-free, reproducible annotation test set from an OSHA CSV."""

import argparse
import csv
import random
import re
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


ANNOTATION_FIELDS = (
    "primary_cause",
    "work_activity",
    "equipment_involved",
    "missing_control",
)
ID_CANDIDATES = ("recordid", "id", "oshaid", "inspectionid")
NARRATIVE_CANDIDATES = (
    "narrative",
    "finalnarrative",
    "accidentnarrative",
    "incidentdescription",
    "description",
)
CONSTRUCTION_CANDIDATES = (
    "primarynaics",
    "naics",
    "industrydescription",
    "industrysector",
    "industry",
    "sector",
)


def normalize_column_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.lower())


def resolve_column(headers: Sequence[str], requested: Optional[str], candidates: Sequence[str], role: str) -> str:
    normalized = {normalize_column_name(header): header for header in headers}
    if requested:
        key = normalize_column_name(requested)
        if key not in normalized:
            raise ValueError(f"{role} column {requested!r} was not found. Available columns: {', '.join(headers)}")
        return normalized[key]

    for candidate in candidates:
        if candidate in normalized:
            return normalized[candidate]
    raise ValueError(
        f"Could not identify the {role} column. Specify it with --{role.replace(' ', '-')}-column. "
        f"Available columns: {', '.join(headers)}"
    )


def read_dataset(path: Path) -> Tuple[List[str], List[Dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not reader.fieldnames:
            raise ValueError("The input CSV must have a header row.")
        headers = [header.strip() for header in reader.fieldnames]
        if any(not header for header in headers):
            raise ValueError("The input CSV contains an empty column name.")
        if len(set(headers)) != len(headers):
            raise ValueError("The input CSV contains duplicate column names.")
        rows = [
            {header: (row.get(original) or "").strip() for header, original in zip(headers, reader.fieldnames)}
            for row in reader
            if any(value and value.strip() for value in row.values() if value is not None)
        ]
    return headers, rows


def is_construction_record(value: str, column: str, pattern: Optional[str]) -> bool:
    if pattern:
        return re.search(pattern, value, flags=re.IGNORECASE) is not None

    name = normalize_column_name(column)
    if "naics" in name:
        return re.match(r"^\s*23(?:\D|$|\d)", value) is not None
    if "sic" in name:
        code = re.sub(r"\D", "", value)
        return code in {"15", "16", "17"} or code.startswith(("15", "16", "17"))
    if re.search(r"\bnon[\s-]*construction\b", value, flags=re.IGNORECASE):
        return False
    return re.search(r"\bconstruction\b", value, flags=re.IGNORECASE) is not None


def find_construction_column(headers: Sequence[str]) -> Optional[str]:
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


def write_csv(path: Path, headers: Sequence[str], rows: Iterable[Dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=headers, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def prepare_dataset(
    input_path: Path,
    output_dir: Path,
    id_column: Optional[str] = None,
    narrative_column: Optional[str] = None,
    construction_column: Optional[str] = None,
    construction_pattern: Optional[str] = None,
    test_size: int = 150,
    random_state: int = 42,
) -> Tuple[Path, Path, Path]:
    if test_size < 1:
        raise ValueError("--test-size must be a positive integer.")
    if construction_pattern:
        re.compile(construction_pattern)

    headers, rows = read_dataset(input_path)
    id_field = resolve_column(headers, id_column, ID_CANDIDATES, "record ID")
    narrative_field = resolve_column(headers, narrative_column, NARRATIVE_CANDIDATES, "narrative")
    if id_field == narrative_field:
        raise ValueError("The record ID and narrative columns must be different.")

    selected_construction_column = construction_column or find_construction_column(headers)
    if selected_construction_column:
        selected_construction_column = resolve_column(headers, selected_construction_column, (), "construction filter")
        rows = [
            row for row in rows
            if is_construction_record(row.get(selected_construction_column, ""), selected_construction_column, construction_pattern)
        ]
    elif construction_pattern:
        raise ValueError("--construction-pattern requires --construction-column.")
    else:
        print(
            "Warning: no industry/NAICS column was identified; no construction filter was applied.",
            file=sys.stderr,
        )

    for row in rows:
        if not row.get(id_field):
            raise ValueError("A filtered dataset row has a blank record ID.")
        if not row.get(narrative_field):
            raise ValueError(f"Record {row[id_field]!r} has a blank narrative.")

    ids = [row[id_field] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("Record IDs must be unique after filtering.")
    if len(rows) < test_size:
        raise ValueError(
            f"Only {len(rows)} records remain after filtering; cannot select {test_size}. "
            "Use --test-size or review the construction filter."
        )

    selected_indices = sorted(random.Random(random_state).sample(range(len(rows)), test_size))
    selected = [rows[index] for index in selected_indices]
    public_rows = [
        {"Record_ID": row[id_field], "narrative": row[narrative_field]}
        for row in selected
    ]
    hidden_headers = ["Record_ID"] + [
        header for header in headers if header not in {id_field, narrative_field}
    ]
    hidden_rows = [
        {"Record_ID": row[id_field], **{header: row.get(header, "") for header in headers if header not in {id_field, narrative_field}}}
        for row in selected
    ]
    template_headers = ["Record_ID", "narrative", *ANNOTATION_FIELDS]
    template_rows = [
        {**row, **{field: "" for field in ANNOTATION_FIELDS}}
        for row in public_rows
    ]

    output_dir.mkdir(parents=True, exist_ok=True)
    test_path = output_dir / f"test_{test_size}.csv"
    hidden_path = output_dir / f"test_{test_size}_hidden_labels.csv"
    template_path = output_dir / f"annotation_template_{test_size}.csv"
    write_csv(test_path, ["Record_ID", "narrative"], public_rows)
    write_csv(hidden_path, hidden_headers, hidden_rows)
    write_csv(template_path, template_headers, template_rows)
    return test_path, hidden_path, template_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_csv", type=Path, help="Path to the Kaggle OSHA source CSV.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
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
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    try:
        paths = prepare_dataset(
            args.input_csv,
            args.output_dir,
            id_column=args.id_column,
            narrative_column=args.narrative_column,
            construction_column=args.construction_column,
            construction_pattern=args.construction_pattern,
            test_size=args.test_size,
            random_state=args.random_state,
        )
    except (OSError, ValueError, re.error) as error:
        parser.error(str(error))
    print("Created:")
    for path in paths:
        print(f"  {path}")


if __name__ == "__main__":
    main()
