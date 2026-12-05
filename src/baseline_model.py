#!/usr/bin/env python3
"""CPU baseline for construction accident information extraction."""

import argparse
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.annotator_agreement import ANNOTATION_FIELDS, normalize_label
from src.prepare_dataset import (
    ID_CANDIDATES,
    NARRATIVE_CANDIDATES,
    _detect_encoding_and_headers,
    find_construction_column,
    is_construction_record,
    normalize_column_name,
    resolve_column,
)


EVENT_CODE_CANDIDATES = (
    "eventtitle",
    "event",
    "eventtype",
    "accidenttype",
    "naturetitle",
    "nature",
)

CODED_OSHA_COLUMNS = {
    "degreeofinjury",
    "bodypart",
    "partofbodytitle",
    "constructionenduse",
    "event",
    "eventtitle",
    "nature",
    "naturetitle",
    "hospitalized",
    "amputation",
}

EVENT_TO_PRIMARY_CAUSE_PATTERNS: Tuple[Tuple[str, str], ...] = (
    (r"\bstruck\b|\bhit\s+by\b|\bfalling\s+object|\bflying\s+object", "struck-by object/equipment"),
    (r"\bfall\b|\bfalls\b|\bfallen\b|\bslip\b|\btrip\b", "fall from height"),
    (r"\bcaught|compressed|crushed|pinched|entangl\w*", "caught-in/between"),
    (r"\belectr\w*|shock|arc flash|contact with.*power|energized\b", "electrocution"),
    (r"\btrench|excavation|cave[\s-]*in|collaps\w*", "trench/collapse"),
    (r"\boverexertion|heat|thermal|strain|sprain|dehydrat\w*", "overexertion/heat"),
)

NARRATIVE_CAUSE_RULES: Tuple[Tuple[str, str], ...] = (
    (r"\btrench\b.*\b(?:collaps\w*|cav(?:e|ed|ing)[\s-]*in)\b|\b(?:collaps\w*|cav(?:e|ed|ing)[\s-]*in)\b.*\btrench\b|\bexcavation\s+collaps\w*", "trench/collapse"),
    (r"\belectrocut\w*|\belectric(?:al)?\s+shock|\bpower\s*line|\bhigh\s+voltage|\barc\s+flash|\benergized\s+(?:wire|panel|circuit)\b", "electrocution"),
    (r"\bfell\b|\bfall\s+from\b|\bfallen\s+from\b|\bdrop(?:ped)?\s+\d+\s*(?:ft|feet|foot)\b", "fall from height"),
    (r"\bcaught[\s-]*(?:in|between)|\bcrushed\s+between|\bpinched\s+between|\bpinned\s+(?:under|between|against)\b", "caught-in/between"),
    (r"\bstruck\s+by|\bhit\s+by|\bbacked\s+(?:over|into)\b|\bfalling\s+(?:beam|pipe|brick|object|load|material)\b", "struck-by object/equipment"),
    (r"\bheat\s*(?:stroke|exhaustion|stress|illness)|\boverexertion|\bdehydrat\w*", "overexertion/heat"),
)

WORK_ACTIVITY_RULES: Tuple[Tuple[str, str], ...] = (
    (r"\broof(?:ing)?\b|\bshingl", "roofing"),
    (r"\btrench(?:ing)?\b|\bexcavat", "trench excavation"),
    (r"\bscaffold(?:ing)?\s+(?:erect|assembl|dismantl|build|tear)", "scaffolding assembly"),
    (r"\bsteel\s+erect|\biron\s*work|\bstructural\s+steel", "steel erection"),
    (r"\bconcrete\b|\bpour(?:ing)?\s+(?:slab|footing|foundation|concrete)|\bformwork", "concrete pouring"),
    (r"\bweld(?:ing)?\b|\btorch\s+cut", "welding"),
    (r"\belectrical\b|\bwiring\b|\bconduit\b|\bbreaker\s+panel", "electrical wiring"),
    (r"\bdemolit|\btear(?:ing)?\s+down", "demolition"),
    (r"\bfram(?:ing|e)\b|\bcarpent|\bdrywall|\bsheathing", "carpentry framing"),
    (r"\bpaint(?:ing)?\b", "painting"),
    (r"\bpav(?:ing|e)\b|\basphalt\b|\bgrad(?:ing|e)\b|\bhighway|\broad\s*work", "road paving"),
    (r"\bpipe\s*(?:lay|install|fit)|\bplumb", "pipe installation"),
    (r"\bdrill(?:ing)?\b|\bbor(?:ing)?\b", "drilling"),
    (r"\bload(?:ing)?\b|\bunload(?:ing)?\b|\bhoist(?:ing)?\b|\brigging\b", "material handling"),
)

EQUIPMENT_RULES: Tuple[Tuple[str, str], ...] = (
    (r"\bscaffold(?:ing)?\b", "scaffold"),
    (r"\b(?:extension|step|a-frame)?\s*ladder\b", "ladder"),
    (r"\bcrane\b", "crane"),
    (r"\bforklift\b|\bpowered\s+industrial\s+truck\b", "forklift"),
    (r"\bexcavator\b|\btrackhoe\b", "excavator"),
    (r"\bbackhoe\b", "backhoe"),
    (r"\bbulldozer\b|\bdozer\b", "bulldozer"),
    (r"\b(?:aerial|boom|scissor|man)\s*lift\b", "aerial lift"),
    (r"\bdump\s+truck\b", "dump truck"),
    (r"\btruck\b|\btrailer\b", "truck"),
    (r"\b(?:circular|skill|miter|table|chain|power)\s*saw\b|\bsaw\b", "power saw"),
    (r"\bnail\s*gun\b|\bpneumatic\s+nailer\b", "nail gun"),
    (r"\bgrinder\b", "grinder"),
    (r"\bjackhammer\b", "jackhammer"),
    (r"\bdrill\b", "drill"),
    (r"\bcompressor\b", "compressor"),
    (r"\bhoist\b|\bwinch\b", "hoist"),
)

MISSING_CONTROL_RULES: Tuple[Tuple[str, str], ...] = (
    (
        r"\b(?:no|without|lack(?:ing|ed)?|missing|not\s+wearing|unclipped|unhooked)\b[^.]{0,40}\b(?:harness|lanyard|fall\s+protection|fall\s+arrest|tie[\s-]*off|guardrail)\b"
        r"|\bunprotected\s+(?:edge|roof|opening|hole|floor)\b|\bno\s+guardrail",
        "fall arrest harness/guardrail",
    ),
    (
        r"\b(?:no|without|lack(?:ing|ed)?|missing|unshored|unprotected)\b[^.]{0,40}\b(?:shor(?:ing|ed)|trench\s*box|shield|slop(?:ing|ed)|bench(?:ing|ed))\b"
        r"|\bunshored\s+(?:trench|excavation)",
        "trench shoring",
    ),
    (
        r"\b(?:not\s+locked\s+out|no\s+lockout|without\s+lockout|failed\s+to\s+(?:de[\s-]*energize|lock\s+out)|still\s+energized|live\s+circuit)\b",
        "lockout/tagout",
    ),
    (
        r"\b(?:no|without|lack(?:ing|ed)?)\b[^.]{0,30}\b(?:spotter|flagman|flagger|exclusion\s+zone|barricade)\b",
        "spotter/exclusion zone",
    ),
    (
        r"\b(?:missing|removed|without|no)\b[^.]{0,30}\b(?:machine\s+guard|blade\s+guard|safety\s+guard|guarding)\b",
        "machine guarding",
    ),
)


def _match_first_rule(text: str, rules: Sequence[Tuple[str, str]], default: str) -> str:
    lowered = text.lower()
    for pattern, label in rules:
        if re.search(pattern, lowered):
            return label
    return default


def predict_primary_cause_rules(narrative: str) -> str:
    """Rule-based fallback classifier for primary_cause."""
    return _match_first_rule(narrative, NARRATIVE_CAUSE_RULES, "other")


def extract_work_activity(narrative: str) -> str:
    """Extract normalized construction work activity from narrative text."""
    return _match_first_rule(narrative, WORK_ACTIVITY_RULES, "not stated")


def extract_equipment_involved(narrative: str) -> str:
    """Extract primary construction equipment mentioned in narrative text."""
    return _match_first_rule(narrative, EQUIPMENT_RULES, "not stated")


def extract_missing_control(narrative: str) -> str:
    """Extract explicitly evidenced missing/failed safety control from narrative."""
    return _match_first_rule(narrative, MISSING_CONTROL_RULES, "not stated")


def map_event_code_to_primary_cause(event_text: str) -> str:
    """Map an OSHA Event/Nature string in the training split to canonical primary_cause."""
    cleaned = (event_text or "").strip().lower()
    if not cleaned:
        return "other"
    for pattern, target in EVENT_TO_PRIMARY_CAUSE_PATTERNS:
        if re.search(pattern, cleaned):
            return target
    return "other"


def _build_tfidf_pipeline() -> Pipeline:
    """Build a TF-IDF + LogisticRegression text classifier."""
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=5000,
                    ngram_range=(1, 2),
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=500,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )


def _load_test_narratives(test_csv: Path) -> pd.DataFrame:
    """Load test_150.csv and verify no coded OSHA columns are present."""
    encoding, headers = _detect_encoding_and_headers(test_csv)
    normalized_headers = {normalize_column_name(h): h for h in headers}
    coded = set(normalized_headers) & CODED_OSHA_COLUMNS
    if coded:
        coded_names = [normalized_headers[k] for k in sorted(coded)]
        raise ValueError(
            f"Input file {test_csv} contains coded OSHA columns "
            f"({', '.join(coded_names)}); pass the stripped test_150.csv instead."
        )
    if "Record_ID" not in headers or "narrative" not in headers:
        raise ValueError(f"{test_csv} must contain 'Record_ID' and 'narrative' columns.")

    df = pd.read_csv(
        test_csv,
        usecols=["Record_ID", "narrative"],
        dtype=str,
        keep_default_na=False,
        low_memory=False,
        encoding=encoding,
    )
    df["Record_ID"] = df["Record_ID"].str.strip()
    df["narrative"] = df["narrative"].str.strip()
    return df


def _load_raw_training_split(
    raw_csv: Path,
    excluded_ids: set,
    excluded_narratives: set,
) -> Optional[Tuple[pd.Series, pd.Series]]:
    """Load non-test construction rows from raw OSHA CSV without leaking test records."""
    encoding, headers = _detect_encoding_and_headers(raw_csv)
    id_col = resolve_column(headers, None, ID_CANDIDATES, "record ID")
    narrative_col = resolve_column(headers, None, NARRATIVE_CANDIDATES, "narrative")
    construction_col = find_construction_column(headers)

    event_col: Optional[str] = None
    normalized = {normalize_column_name(h): h for h in headers}
    for cand in EVENT_CODE_CANDIDATES:
        if cand in normalized:
            event_col = normalized[cand]
            break
    if not event_col:
        return None

    use_cols = [id_col, narrative_col, event_col]
    if construction_col and construction_col not in use_cols:
        use_cols.append(construction_col)

    raw_df = pd.read_csv(
        raw_csv,
        usecols=use_cols,
        dtype=str,
        keep_default_na=False,
        low_memory=False,
        encoding=encoding,
    )
    for col in raw_df.columns:
        raw_df[col] = raw_df[col].str.strip()

    if construction_col:
        mask = raw_df[construction_col].apply(
            lambda val: is_construction_record(val, construction_col, None)
        )
        raw_df = raw_df.loc[mask]

    # Exclude all test Record_IDs and matching narratives from training.
    raw_df = raw_df.loc[
        (~raw_df[id_col].isin(excluded_ids))
        & (~raw_df[narrative_col].isin(excluded_narratives))
        & (raw_df[narrative_col] != "")
        & (raw_df[event_col] != "")
    ]
    if len(raw_df) < 20:
        return None

    labels = raw_df[event_col].apply(map_event_code_to_primary_cause)
    if labels.nunique() < 2:
        return None
    return raw_df[narrative_col], labels


def _predict_primary_cause_cv(annotations_df: pd.DataFrame) -> pd.Series:
    """Out-of-fold StratifiedKFold TF-IDF predictions when evaluating via CV."""
    narratives = annotations_df["narrative"]
    labels = annotations_df["primary_cause"].apply(
        lambda val: normalize_label(val, "primary_cause")
    )
    valid_mask = labels != ""
    preds = narratives.apply(predict_primary_cause_rules)
    valid_labels = labels.loc[valid_mask]
    class_counts = valid_labels.value_counts()
    min_count = int(class_counts.min()) if not class_counts.empty else 0

    if len(valid_labels) >= 10 and valid_labels.nunique() >= 2 and min_count >= 2:
        n_splits = min(5, min_count)
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        valid_idx = valid_labels.index.to_numpy()
        X_valid = narratives.loc[valid_idx].reset_index(drop=True)
        y_valid = valid_labels.reset_index(drop=True)
        oof = pd.Series(index=valid_idx, dtype=object)
        for train_pos, val_pos in skf.split(X_valid, y_valid):
            pipe = _build_tfidf_pipeline()
            pipe.fit(X_valid.iloc[train_pos], y_valid.iloc[train_pos])
            oof.iloc[val_pos] = pipe.predict(X_valid.iloc[val_pos])
        preds.loc[valid_idx] = oof
    return preds


def run_baseline(
    test_csv: Path,
    output_csv: Path,
    raw_csv: Optional[Path] = None,
    cv_annotations_csv: Optional[Path] = None,
) -> Path:
    """Generate baseline predictions for all 4 annotation fields without test leakage."""
    test_df = _load_test_narratives(test_csv)

    primary_preds: Optional[pd.Series] = None
    if cv_annotations_csv is not None:
        encoding, _ = _detect_encoding_and_headers(cv_annotations_csv)
        ann_df = pd.read_csv(
            cv_annotations_csv,
            dtype=str,
            keep_default_na=False,
            low_memory=False,
            encoding=encoding,
        )
        ann_df["Record_ID"] = ann_df["Record_ID"].str.strip()
        ann_df["narrative"] = ann_df["narrative"].str.strip()
        merged = test_df.merge(
            ann_df[["Record_ID", "primary_cause"]],
            on="Record_ID",
            how="left",
        ).fillna("")
        primary_preds = _predict_primary_cause_cv(merged)
        print("Baseline primary_cause mode: 5-fold StratifiedKFold TF-IDF + LogisticRegression")
    elif raw_csv is not None and raw_csv.is_file():
        train_split = _load_raw_training_split(
            raw_csv,
            excluded_ids=set(test_df["Record_ID"]),
            excluded_narratives=set(test_df["narrative"]),
        )
        if train_split is not None:
            X_train, y_train = train_split
            pipe = _build_tfidf_pipeline()
            pipe.fit(X_train, y_train)
            primary_preds = pd.Series(pipe.predict(test_df["narrative"]), index=test_df.index)
            print(
                f"Baseline primary_cause mode: TF-IDF + LogisticRegression trained on "
                f"{len(X_train)} non-test OSHA rows"
            )
        else:
            print(
                "Warning: raw CSV lacked sufficient labeled training rows; "
                "falling back to rule-based baseline.",
                file=sys.stderr,
            )

    if primary_preds is None:
        primary_preds = test_df["narrative"].apply(predict_primary_cause_rules)
        print("Baseline primary_cause mode: rule/lexicon baseline (no training CSV provided)")

    out_df = pd.DataFrame(
        {
            "Record_ID": test_df["Record_ID"],
            "primary_cause": [normalize_label(v, "primary_cause") for v in primary_preds],
            "work_activity": [
                normalize_label(extract_work_activity(n), "work_activity")
                for n in test_df["narrative"]
            ],
            "equipment_involved": [
                normalize_label(extract_equipment_involved(n), "equipment_involved")
                for n in test_df["narrative"]
            ],
            "missing_control": [
                normalize_label(extract_missing_control(n), "missing_control")
                for n in test_df["narrative"]
            ],
        }
    )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_csv, index=False, encoding="utf-8")
    return output_csv


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "test_csv",
        type=Path,
        nargs="?",
        default=Path("data/processed/test_150.csv"),
        help="Path to stripped test_150.csv (Record_ID and narrative only).",
    )
    parser.add_argument(
        "--raw-csv",
        type=Path,
        default=None,
        help="Optional path to Kaggle OSHA CSV to train TF-IDF+LogReg strictly on non-test rows.",
    )
    parser.add_argument(
        "--cv-annotations",
        type=Path,
        default=None,
        help="Optional annotated CSV for out-of-fold StratifiedKFold TF-IDF baseline on primary_cause.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/baseline_predictions.csv"),
        help="Output CSV path for baseline predictions.",
    )
    args = parser.parse_args()

    try:
        out_path = run_baseline(
            args.test_csv,
            args.output,
            raw_csv=args.raw_csv,
            cv_annotations_csv=args.cv_annotations,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
