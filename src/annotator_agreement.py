#!/usr/bin/env python3
"""Calculate normalized percent agreement and Cohen's kappa for two annotation CSVs."""

import argparse
import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import pandas as pd


ANNOTATION_FIELDS = (
    "primary_cause",
    "work_activity",
    "equipment_involved",
    "missing_control",
)
ENCODINGS_TO_TRY = ("utf-8-sig", "cp1252", "latin-1")

CANONICAL_MAPPINGS: Dict[str, Dict[str, str]] = {
    "primary_cause": {
        "fall": "fall from height",
        "falls": "fall from height",
        "fall from height": "fall from height",
        "fall from heights": "fall from height",
        "fall from elevation": "fall from height",
        "fall to lower level": "fall from height",
        "fell from height": "fall from height",
        "struck by": "struck-by object/equipment",
        "struck-by": "struck-by object/equipment",
        "struck by object": "struck-by object/equipment",
        "struck-by object": "struck-by object/equipment",
        "struck by equipment": "struck-by object/equipment",
        "struck-by equipment": "struck-by object/equipment",
        "struck by object/equipment": "struck-by object/equipment",
        "struck-by object/equipment": "struck-by object/equipment",
        "struck by object or equipment": "struck-by object/equipment",
        "caught in": "caught-in/between",
        "caught-in": "caught-in/between",
        "caught between": "caught-in/between",
        "caught-between": "caught-in/between",
        "caught in between": "caught-in/between",
        "caught-in-between": "caught-in/between",
        "caught in/between": "caught-in/between",
        "caught-in/between": "caught-in/between",
        "electrical": "electrocution",
        "electric shock": "electrocution",
        "electrocuted": "electrocution",
        "electrocution": "electrocution",
        "electrocution/shock": "electrocution",
        "contact with electricity": "electrocution",
        "trench": "trench/collapse",
        "collapse": "trench/collapse",
        "trench collapse": "trench/collapse",
        "cave-in": "trench/collapse",
        "cave in": "trench/collapse",
        "excavation collapse": "trench/collapse",
        "trench/cave-in": "trench/collapse",
        "trench/collapse": "trench/collapse",
        "overexertion": "overexertion/heat",
        "heat": "overexertion/heat",
        "heat stress": "overexertion/heat",
        "heat stroke": "overexertion/heat",
        "heat exhaustion": "overexertion/heat",
        "overexertion/heat": "overexertion/heat",
        "overexertion/heat stress": "overexertion/heat",
        "other": "other",
        "misc": "other",
        "miscellaneous": "other",
    },
    "work_activity": {
        "n/a": "not stated",
        "na": "not stated",
        "unknown": "not stated",
        "unclear": "not stated",
        "unspecified": "not stated",
        "not specified": "not stated",
        "not mentioned": "not stated",
        "not stated": "not stated",
    },
    "equipment_involved": {
        "n/a": "not stated",
        "na": "not stated",
        "unknown": "not stated",
        "unclear": "not stated",
        "unspecified": "not stated",
        "not specified": "not stated",
        "not mentioned": "not stated",
        "not stated": "not stated",
        "none": "none",
        "no equipment": "none",
        "no equipment involved": "none",
        "none involved": "none",
    },
    "missing_control": {
        "n/a": "not stated",
        "na": "not stated",
        "unknown": "not stated",
        "unclear": "not stated",
        "unspecified": "not stated",
        "not specified": "not stated",
        "not mentioned": "not stated",
        "not stated": "not stated",
        "fall arrest harness/guardrail": "fall arrest harness/guardrail",
        "fall arrest harness": "fall arrest harness/guardrail",
        "fall arrest/guardrail": "fall arrest harness/guardrail",
        "fall protection": "fall arrest harness/guardrail",
        "harness/guardrail": "fall arrest harness/guardrail",
        "guardrail/fall arrest": "fall arrest harness/guardrail",
        "safety harness": "fall arrest harness/guardrail",
        "guardrail": "fall arrest harness/guardrail",
        "guardrails": "fall arrest harness/guardrail",
        "lockout/tagout": "lockout/tagout",
        "lockout tagout": "lockout/tagout",
        "loto": "lockout/tagout",
        "trench shoring": "trench shoring",
        "shoring": "trench shoring",
        "trench box/shoring": "trench shoring",
        "shoring/trench box": "trench shoring",
        "spotter/exclusion zone": "spotter/exclusion zone",
        "spotter": "spotter/exclusion zone",
        "exclusion zone": "spotter/exclusion zone",
        "flagman/spotter": "spotter/exclusion zone",
    },
}


def normalize_label(value: str, field: str) -> str:
    """Normalize text formatting and map synonymous terms to canonical categories."""
    cleaned = re.sub(r"\s+", " ", (value or "")).strip().lower()
    if not cleaned:
        return ""

    cleaned = cleaned.replace("_", " ")
    cleaned = re.sub(r"\s*/\s*", "/", cleaned)
    cleaned = re.sub(r"\s*-\s*", "-", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .,;")

    field_map = CANONICAL_MAPPINGS.get(field, {})
    return field_map.get(cleaned, cleaned)


def _read_csv_strings(path: Path) -> pd.DataFrame:
    """Read an annotation CSV with string dtypes and encoding fallback."""
    last_error: Optional[Exception] = None
    for encoding in ENCODINGS_TO_TRY:
        try:
            return pd.read_csv(
                path,
                dtype=str,
                keep_default_na=False,
                low_memory=False,
                encoding=encoding,
            )
        except UnicodeDecodeError as error:
            last_error = error
            continue
    raise ValueError(f"Could not decode {path} with supported encodings.") from last_error


def read_annotations(path: Path) -> Dict[str, Dict[str, str]]:
    """Load and normalize annotations keyed by Record_ID."""
    df = _read_csv_strings(path)
    df.columns = [col.strip() for col in df.columns]

    if "Record_ID" not in df.columns:
        raise ValueError(f"{path} must contain a Record_ID column.")
    missing_fields = set(ANNOTATION_FIELDS) - set(df.columns)
    if missing_fields:
        raise ValueError(
            f"{path} is missing annotation columns: {', '.join(sorted(missing_fields))}"
        )

    annotations: Dict[str, Dict[str, str]] = {}
    for line_number, (_, row) in enumerate(df.iterrows(), start=2):
        record_id = (row.get("Record_ID") or "").strip()
        if not record_id:
            raise ValueError(f"{path} has a blank Record_ID on line {line_number}.")
        if record_id in annotations:
            raise ValueError(f"{path} contains duplicate Record_ID {record_id!r}.")
        annotations[record_id] = {
            field: normalize_label(row.get(field, ""), field)
            for field in ANNOTATION_FIELDS
        }
    return annotations


def cohen_kappa(left: Sequence[str], right: Sequence[str]) -> float:
    """Compute unweighted Cohen's kappa for two aligned label sequences."""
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


def _normalize_annotation_dict(
    raw: Dict[str, Dict[str, str]],
) -> Dict[str, Dict[str, str]]:
    """Ensure annotation dictionaries passed directly in Python are normalized."""
    return {
        record_id: {
            field: normalize_label(values.get(field, ""), field)
            for field in ANNOTATION_FIELDS
        }
        for record_id, values in raw.items()
    }


def compare_annotations(
    annotator_a: Dict[str, Dict[str, str]],
    annotator_b: Dict[str, Dict[str, str]],
    expected_overlap: int = 50,
) -> List[Dict[str, object]]:
    """Compute per-field percent agreement and Cohen's kappa over shared records."""
    norm_a = _normalize_annotation_dict(annotator_a)
    norm_b = _normalize_annotation_dict(annotator_b)

    overlap = sorted(set(norm_a) & set(norm_b))
    if len(overlap) != expected_overlap:
        annotated_overlap = [
            record_id
            for record_id in overlap
            if any(norm_a[record_id].values()) and any(norm_b[record_id].values())
        ]
        if len(annotated_overlap) == expected_overlap:
            overlap = annotated_overlap
        else:
            raise ValueError(
                f"Expected {expected_overlap} shared records, found {len(overlap)}. "
                "Provide the intended overlap subset in both files."
            )

    results: List[Dict[str, object]] = []
    for field in ANNOTATION_FIELDS:
        paired = [
            (norm_a[record_id][field], norm_b[record_id][field])
            for record_id in overlap
            if norm_a[record_id][field] and norm_b[record_id][field]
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
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/annotations/agreement_report.csv"),
    )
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
        pd.DataFrame(results).to_csv(args.output, index=False, encoding="utf-8")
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
