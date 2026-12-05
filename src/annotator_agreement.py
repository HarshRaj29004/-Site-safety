#!/usr/bin/env python3
"""Calculate exact agreement and Cohen's kappa for two annotation CSVs."""

import argparse
import csv
import math
import sys
from pathlib import Path
from typing import Dict, List, Sequence


ANNOTATION_FIELDS = (
    "primary_cause",
    "work_activity",
    "equipment_involved",
    "missing_control",
)


def read_annotations(path: Path) -> Dict[str, Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not reader.fieldnames or "Record_ID" not in reader.fieldnames:
            raise ValueError(f"{path} must contain a Record_ID column.")
        missing_fields = set(ANNOTATION_FIELDS) - set(reader.fieldnames)
        if missing_fields:
            raise ValueError(f"{path} is missing annotation columns: {', '.join(sorted(missing_fields))}")
        annotations: Dict[str, Dict[str, str]] = {}
        for line_number, row in enumerate(reader, start=2):
            record_id = (row.get("Record_ID") or "").strip()
            if not record_id:
                raise ValueError(f"{path} has a blank Record_ID on line {line_number}.")
            if record_id in annotations:
                raise ValueError(f"{path} contains duplicate Record_ID {record_id!r}.")
            annotations[record_id] = {
                field: (row.get(field) or "").strip()
                for field in ANNOTATION_FIELDS
            }
    return annotations


def cohen_kappa(left: Sequence[str], right: Sequence[str]) -> float:
    if len(left) != len(right) or not left:
        raise ValueError("Cohen's kappa requires equally sized, non-empty annotation lists.")
    categories = set(left) | set(right)
    observed = sum(first == second for first, second in zip(left, right)) / len(left)
    expected = sum(
        (left.count(category) / len(left)) * (right.count(category) / len(right))
        for category in categories
    )
    if math.isclose(expected, 1.0):
        return 1.0 if math.isclose(observed, 1.0) else 0.0
    return (observed - expected) / (1.0 - expected)


def compare_annotations(
    annotator_a: Dict[str, Dict[str, str]],
    annotator_b: Dict[str, Dict[str, str]],
    expected_overlap: int = 50,
) -> List[Dict[str, object]]:
    overlap = sorted(set(annotator_a) & set(annotator_b))
    if len(overlap) != expected_overlap:
        raise ValueError(
            f"Expected {expected_overlap} shared records, found {len(overlap)}. "
            "Provide the intended overlap subset in both files."
        )

    results: List[Dict[str, object]] = []
    for field in ANNOTATION_FIELDS:
        paired = [
            (annotator_a[record_id][field], annotator_b[record_id][field])
            for record_id in overlap
            if annotator_a[record_id][field] and annotator_b[record_id][field]
        ]
        if not paired:
            results.append({"field": field, "n": 0, "percent_agreement": "", "cohen_kappa": ""})
            continue
        left, right = zip(*paired)
        agreement = sum(first == second for first, second in paired) / len(paired)
        results.append(
            {
                "field": field,
                "n": len(paired),
                "percent_agreement": round(agreement * 100, 2),
                "cohen_kappa": round(cohen_kappa(left, right), 4),
            }
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotator_a", type=Path)
    parser.add_argument("annotator_b", type=Path)
    parser.add_argument("--expected-overlap", type=int, default=50)
    parser.add_argument("--output", type=Path, default=Path("agreement_report.csv"))
    args = parser.parse_args()
    if args.expected_overlap < 1:
        parser.error("--expected-overlap must be a positive integer.")

    try:
        results = compare_annotations(
            read_annotations(args.annotator_a),
            read_annotations(args.annotator_b),
            expected_overlap=args.expected_overlap,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8", newline="") as destination:
            writer = csv.DictWriter(
                destination,
                fieldnames=("field", "n", "percent_agreement", "cohen_kappa"),
            )
            writer.writeheader()
            writer.writerows(results)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    for result in results:
        print(
            f"{result['field']}: n={result['n']}, "
            f"agreement={result['percent_agreement']}%, kappa={result['cohen_kappa']}"
        )
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
