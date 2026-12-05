#!/usr/bin/env python3
"""Evaluate baseline and LLM predictions against human ground truth and post-hoc OSHA codes."""

import argparse
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.annotator_agreement import (
    ANNOTATION_FIELDS,
    _read_csv_strings,
    normalize_label,
    read_annotations,
)
from src.baseline_model import EVENT_CODE_CANDIDATES, map_event_code_to_primary_cause
from src.prepare_dataset import normalize_column_name


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def token_f1(pred: str, gold: str) -> float:
    """Compute bag-of-tokens F1 between two normalized short-text extractions."""
    pred_tokens = _tokenize(pred)
    gold_tokens = _tokenize(gold)
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0

    gold_counts: Dict[str, int] = {}
    for tok in gold_tokens:
        gold_counts[tok] = gold_counts.get(tok, 0) + 1

    overlap = 0
    for tok in pred_tokens:
        if gold_counts.get(tok, 0) > 0:
            overlap += 1
            gold_counts[tok] -= 1

    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(gold_tokens)
    return 2.0 * precision * recall / (precision + recall)


def evaluate_model(
    model_name: str,
    gold: Dict[str, Dict[str, str]],
    preds: Dict[str, Dict[str, str]],
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    """Evaluate a single prediction set across all 4 annotation fields."""
    shared_ids = sorted(set(gold) & set(preds))
    if not shared_ids:
        raise ValueError(f"No overlapping Record_IDs between ground truth and {model_name} predictions.")

    summary_rows: List[Dict[str, object]] = []
    per_class_rows: List[Dict[str, object]] = []

    for field in ANNOTATION_FIELDS:
        paired = [
            (preds[rid][field] or "not stated", gold[rid][field])
            for rid in shared_ids
            if gold[rid][field]
        ]
        if not paired:
            summary_rows.append(
                {
                    "model": model_name,
                    "field": field,
                    "n": 0,
                    "exact_match_pct": "",
                    "macro_f1_or_token_f1": "",
                    "weighted_f1": "",
                }
            )
            continue

        y_pred, y_true = zip(*paired)
        exact_acc = accuracy_score(y_true, y_pred)

        if field == "primary_cause":
            macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
            weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
            summary_rows.append(
                {
                    "model": model_name,
                    "field": field,
                    "n": len(paired),
                    "exact_match_pct": round(exact_acc * 100, 2),
                    "macro_f1_or_token_f1": round(macro_f1, 4),
                    "weighted_f1": round(weighted_f1, 4),
                }
            )
            cls_report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
            for label, metrics in cls_report.items():
                if label in {"accuracy", "macro avg", "weighted avg"}:
                    continue
                per_class_rows.append(
                    {
                        "model": model_name,
                        "class_label": label,
                        "precision": round(metrics["precision"], 4),
                        "recall": round(metrics["recall"], 4),
                        "f1": round(metrics["f1-score"], 4),
                        "support": int(metrics["support"]),
                    }
                )
        else:
            avg_tok_f1 = sum(token_f1(p, g) for p, g in paired) / len(paired)
            summary_rows.append(
                {
                    "model": model_name,
                    "field": field,
                    "n": len(paired),
                    "exact_match_pct": round(exact_acc * 100, 2),
                    "macro_f1_or_token_f1": round(avg_tok_f1, 4),
                    "weighted_f1": "",
                }
            )

    return summary_rows, per_class_rows


def paired_mcnemar_summary(
    gold: Dict[str, Dict[str, str]],
    baseline_preds: Dict[str, Dict[str, str]],
    llm_preds: Dict[str, Dict[str, str]],
) -> Optional[Dict[str, object]]:
    """Compute paired win/tie/loss and McNemar chi-square on primary_cause accuracy."""
    shared_ids = sorted(set(gold) & set(baseline_preds) & set(llm_preds))
    scored_ids = [rid for rid in shared_ids if gold[rid]["primary_cause"]]
    if not scored_ids:
        return None

    both_correct = 0
    both_wrong = 0
    baseline_only = 0
    llm_only = 0
    for rid in scored_ids:
        g = gold[rid]["primary_cause"]
        b_ok = (baseline_preds[rid]["primary_cause"] or "other") == g
        l_ok = (llm_preds[rid]["primary_cause"] or "other") == g
        if b_ok and l_ok:
            both_correct += 1
        elif b_ok and not l_ok:
            baseline_only += 1
        elif l_ok and not b_ok:
            llm_only += 1
        else:
            both_wrong += 1

    discordant = baseline_only + llm_only
    chi2 = ((abs(baseline_only - llm_only) - 1) ** 2 / discordant) if discordant > 0 else 0.0
    return {
        "n": len(scored_ids),
        "both_correct": both_correct,
        "llm_only_correct": llm_only,
        "baseline_only_correct": baseline_only,
        "both_wrong": both_wrong,
        "mcnemar_chi2": round(chi2, 4),
    }


def posthoc_hidden_code_check(
    hidden_codes_csv: Path,
    model_preds: Dict[str, Dict[str, Dict[str, str]]],
) -> List[Dict[str, object]]:
    """Compare predicted primary_cause against hidden OSHA event codes."""
    hidden_df = _read_csv_strings(hidden_codes_csv)
    hidden_df.columns = [col.strip() for col in hidden_df.columns]
    if "Record_ID" not in hidden_df.columns:
        return []

    normalized_cols = {normalize_column_name(c): c for c in hidden_df.columns}
    event_col: Optional[str] = None
    for cand in EVENT_CODE_CANDIDATES:
        if cand in normalized_cols:
            event_col = normalized_cols[cand]
            break
    if not event_col:
        return []

    osha_causes: Dict[str, str] = {}
    for _, row in hidden_df.iterrows():
        rid = row["Record_ID"].strip()
        raw_event = row[event_col].strip()
        if rid and raw_event:
            osha_causes[rid] = normalize_label(
                map_event_code_to_primary_cause(raw_event), "primary_cause"
            )

    rows: List[Dict[str, object]] = []
    for model_name, preds in model_preds.items():
        shared = [rid for rid in osha_causes if rid in preds and preds[rid]["primary_cause"]]
        if not shared:
            continue
        matches = sum(preds[rid]["primary_cause"] == osha_causes[rid] for rid in shared)
        rows.append(
            {
                "model": model_name,
                "osha_code_column": event_col,
                "n": len(shared),
                "posthoc_osha_alignment_pct": round(matches / len(shared) * 100, 2),
            }
        )
    return rows


def run_evaluation(
    gold_csv: Path,
    baseline_csv: Optional[Path] = None,
    llm_csv: Optional[Path] = None,
    hidden_codes_csv: Optional[Path] = None,
    output_csv: Path = Path("data/processed/evaluation_report.csv"),
) -> Tuple[Path, Optional[Path]]:
    """Run evaluation across provided model prediction CSVs."""
    if baseline_csv is None and llm_csv is None:
        raise ValueError("Provide at least one prediction file via --baseline or --llm.")

    gold = read_annotations(gold_csv)
    model_preds: Dict[str, Dict[str, Dict[str, str]]] = {}
    if baseline_csv is not None:
        model_preds["baseline"] = read_annotations(baseline_csv)
    if llm_csv is not None:
        model_preds["llm"] = read_annotations(llm_csv)

    all_summary: List[Dict[str, object]] = []
    all_per_class: List[Dict[str, object]] = []
    for model_name, preds in model_preds.items():
        summary_rows, per_class_rows = evaluate_model(model_name, gold, preds)
        all_summary.extend(summary_rows)
        all_per_class.extend(per_class_rows)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(all_summary).to_csv(output_csv, index=False, encoding="utf-8")

    per_class_path: Optional[Path] = None
    if all_per_class:
        per_class_path = output_csv.with_name(f"{output_csv.stem}_per_class.csv")
        pd.DataFrame(all_per_class).to_csv(per_class_path, index=False, encoding="utf-8")

    print("Evaluation Summary")
    for row in all_summary:
        metric_name = "macro_f1" if row["field"] == "primary_cause" else "token_f1"
        print(
            f"[{row['model']}] {row['field']} (n={row['n']}): "
            f"exact={row['exact_match_pct']}%, {metric_name}={row['macro_f1_or_token_f1']}"
        )

    if "baseline" in model_preds and "llm" in model_preds:
        mcnemar = paired_mcnemar_summary(gold, model_preds["baseline"], model_preds["llm"])
        if mcnemar is not None:
            print(
                f"Paired primary_cause McNemar (n={mcnemar['n']}): "
                f"both_ok={mcnemar['both_correct']}, llm_only={mcnemar['llm_only_correct']}, "
                f"baseline_only={mcnemar['baseline_only_correct']}, both_wrong={mcnemar['both_wrong']}, "
                f"chi2={mcnemar['mcnemar_chi2']}"
            )

    if hidden_codes_csv is not None:
        posthoc_rows = posthoc_hidden_code_check(hidden_codes_csv, model_preds)
        if posthoc_rows:
            print("Hidden OSHA Code Alignment")
            for prow in posthoc_rows:
                print(
                    f"[{prow['model']}] vs {prow['osha_code_column']} "
                    f"(n={prow['n']}): alignment={prow['posthoc_osha_alignment_pct']}%"
                )

    print(f"Saved {output_csv}")
    if per_class_path is not None:
        print(f"Saved {per_class_path}")
    return output_csv, per_class_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "gold_csv",
        type=Path,
        nargs="?",
        default=Path("data/annotations/annotator_1_150.csv"),
        help="Ground-truth human annotation CSV (e.g. data/annotations/annotator_1_150.csv).",
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        default=None,
        help="Path to baseline_predictions.csv.",
    )
    parser.add_argument(
        "--llm",
        type=Path,
        default=None,
        help="Path to llm_predictions.csv from Colab extraction.",
    )
    parser.add_argument(
        "--hidden-codes",
        type=Path,
        default=None,
        help="Optional test_150_hidden_codes.csv for post-hoc external validation.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/evaluation_report.csv"),
        help="Output CSV path for the summary evaluation report.",
    )
    args = parser.parse_args()

    try:
        run_evaluation(
            args.gold_csv,
            baseline_csv=args.baseline,
            llm_csv=args.llm,
            hidden_codes_csv=args.hidden_codes,
            output_csv=args.output,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
