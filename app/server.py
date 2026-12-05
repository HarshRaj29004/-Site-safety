#!/usr/bin/env python3
"""Lightweight local web server for OSHA construction accident extraction showcase."""

import argparse
import json
import re
import sys
from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import parse_qs, urlparse

import pandas as pd

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.annotator_agreement import ANNOTATION_FIELDS, _read_csv_strings, normalize_label
from src.baseline_model import (
    EQUIPMENT_RULES,
    MISSING_CONTROL_RULES,
    NARRATIVE_CAUSE_RULES,
    WORK_ACTIVITY_RULES,
    _build_tfidf_pipeline,
    _load_raw_training_split,
    extract_equipment_involved,
    extract_missing_control,
    extract_work_activity,
    predict_primary_cause_rules,
)


STATIC_DIR = Path(__file__).resolve().parent / "static"

RECOMMENDED_CONTROLS: Dict[str, str] = {
    "fall from height": "Enforce 100% tie-off with personal fall arrest systems, guardrails, or hole covers above 6 ft.",
    "struck-by object/equipment": "Establish swing-radius barricades, overhead load exclusion zones, and dedicated spotters.",
    "caught-in/between": "Verify lockout/tagout, machine guarding, and pinch-point clearance before maintenance or rigging.",
    "electrocution": "De-energize circuits, apply lockout/tagout, and maintain OSHA minimum approach distances from overhead lines.",
    "trench/collapse": "Install trench boxes, shoring, or proper sloping/benching and inspect excavations daily before entry.",
    "overexertion/heat": "Schedule hydration/shade rest cycles, mechanical lifting aids, and heat-acclimatization protocols.",
    "other": "Conduct a job hazard analysis (JHA) and verify site-specific engineering and PPE controls.",
}

SAMPLE_NARRATIVES: List[Dict[str, str]] = [
    {
        "title": "Roofing Fall (No Harness)",
        "narrative": "A roofer was installing shingles on a two-story residential roof without a fall arrest harness or guardrail when he slipped near the unprotected edge and fell 22 feet to the concrete driveway.",
    },
    {
        "title": "Unshored Trench Cave-In",
        "narrative": "A laborer was laying sewer pipe inside an 8-foot unshored trench with an excavator nearby when the east wall collapsed and buried him up to his chest.",
    },
    {
        "title": "Energized Panel Shock (No LOTO)",
        "narrative": "An electrician was replacing a breaker inside a commercial building; the 480V panel was still energized and had not been locked out, causing severe electrical shock.",
    },
    {
        "title": "Crane Beam Struck-By",
        "narrative": "During structural steel erection, an ironworker was struck by a swinging steel beam hoisted by a crane because no spotter or exclusion zone was in place.",
    },
]


def _collect_evidence_spans(narrative: str) -> List[Dict[str, str]]:
    """Find matched rule spans in the narrative for UI evidence highlighting."""
    rule_groups: Tuple[Tuple[str, Sequence[Tuple[str, str]]], ...] = (
        ("primary_cause", NARRATIVE_CAUSE_RULES),
        ("work_activity", WORK_ACTIVITY_RULES),
        ("equipment_involved", EQUIPMENT_RULES),
        ("missing_control", MISSING_CONTROL_RULES),
    )
    spans: List[Dict[str, str]] = []
    for field, rules in rule_groups:
        for pattern, label in rules:
            match = re.search(pattern, narrative, flags=re.IGNORECASE)
            if match:
                spans.append(
                    {
                        "field": field,
                        "label": label,
                        "matched_text": match.group(0),
                        "start": match.start(),
                        "end": match.end(),
                    }
                )
                break
    return spans


class SafetyAppContext:
    """Holds lightweight CPU models and cached dataset paths for the web UI."""

    def __init__(self, data_dir: Path, raw_csv: Optional[Path] = None) -> None:
        self.data_dir = data_dir
        self.tfidf_pipeline = None
        self.model_mode = "rules"
        self.training_rows = 0

        if raw_csv is not None and raw_csv.is_file():
            test_csv = data_dir / "processed" / "test_150.csv"
            excluded_ids: set = set()
            excluded_narratives: set = set()
            if test_csv.is_file():
                test_df = _read_csv_strings(test_csv)
                if "Record_ID" in test_df.columns:
                    excluded_ids = set(test_df["Record_ID"].str.strip())
                if "narrative" in test_df.columns:
                    excluded_narratives = set(test_df["narrative"].str.strip())

            split = _load_raw_training_split(raw_csv, excluded_ids, excluded_narratives)
            if split is not None:
                X_train, y_train = split
                pipe = _build_tfidf_pipeline()
                pipe.fit(X_train, y_train)
                self.tfidf_pipeline = pipe
                self.model_mode = "tfidf+rules"
                self.training_rows = len(X_train)

    def analyze_narrative(self, narrative: str) -> Dict[str, Any]:
        text = (narrative or "").strip()
        if not text:
            raise ValueError("Narrative text cannot be empty.")

        cause_probs: List[Dict[str, Any]] = []
        if self.tfidf_pipeline is not None:
            raw_cause = str(self.tfidf_pipeline.predict([text])[0])
            primary_cause = normalize_label(raw_cause, "primary_cause")
            clf = self.tfidf_pipeline.named_steps["clf"]
            probs = self.tfidf_pipeline.predict_proba([text])[0]
            ranked = sorted(zip(clf.classes_, probs), key=lambda pair: pair[1], reverse=True)
            cause_probs = [
                {"label": str(label), "probability": round(float(prob) * 100, 1)}
                for label, prob in ranked[:5]
            ]
        else:
            primary_cause = normalize_label(predict_primary_cause_rules(text), "primary_cause")

        work_activity = normalize_label(extract_work_activity(text), "work_activity")
        equipment_involved = normalize_label(extract_equipment_involved(text), "equipment_involved")
        missing_control = normalize_label(extract_missing_control(text), "missing_control")

        return {
            "primary_cause": primary_cause,
            "work_activity": work_activity,
            "equipment_involved": equipment_involved,
            "missing_control": missing_control,
            "recommended_control": RECOMMENDED_CONTROLS.get(
                primary_cause, RECOMMENDED_CONTROLS["other"]
            ),
            "model_mode": self.model_mode,
            "cause_probabilities": cause_probs,
            "evidence_spans": _collect_evidence_spans(text),
        }

    def _safe_read_records(self, path: Path) -> List[Dict[str, Any]]:
        if not path.is_file():
            return []
        df = _read_csv_strings(path)
        return df.to_dict(orient="records")

    def get_overview(self) -> Dict[str, Any]:
        processed = self.data_dir / "processed"
        annotations = self.data_dir / "annotations"

        test_rows = self._safe_read_records(processed / "test_150.csv")
        baseline_rows = self._safe_read_records(processed / "baseline_predictions.csv")
        llm_rows = self._safe_read_records(processed / "llm_predictions.csv")
        ann1_rows = self._safe_read_records(annotations / "annotator_1_150.csv")

        labeled_count = sum(
            1 for row in ann1_rows if any((row.get(f) or "").strip() for f in ANNOTATION_FIELDS)
        )

        return {
            "model_mode": self.model_mode,
            "training_rows": self.training_rows,
            "counts": {
                "test_records": len(test_rows),
                "annotated_records": labeled_count,
                "baseline_predictions": len(baseline_rows),
                "llm_predictions": len(llm_rows),
            },
            "agreement_report": self._safe_read_records(annotations / "agreement_report.csv"),
            "evaluation_report": self._safe_read_records(processed / "evaluation_report.csv"),
            "evaluation_per_class": self._safe_read_records(
                processed / "evaluation_report_per_class.csv"
            ),
            "samples": SAMPLE_NARRATIVES,
        }

    def get_records(
        self,
        query: str = "",
        cause: str = "",
        offset: int = 0,
        limit: int = 25,
    ) -> Dict[str, Any]:
        processed = self.data_dir / "processed"
        annotations = self.data_dir / "annotations"

        test_path = processed / "test_150.csv"
        if not test_path.is_file():
            return {"total": 0, "offset": offset, "limit": limit, "records": []}

        test_df = _read_csv_strings(test_path)
        base_map = {
            r["Record_ID"]: r
            for r in self._safe_read_records(processed / "baseline_predictions.csv")
            if r.get("Record_ID")
        }
        llm_map = {
            r["Record_ID"]: r
            for r in self._safe_read_records(processed / "llm_predictions.csv")
            if r.get("Record_ID")
        }
        gold_map = {
            r["Record_ID"]: r
            for r in self._safe_read_records(annotations / "annotator_1_150.csv")
            if r.get("Record_ID")
        }

        q_lower = query.strip().lower()
        cause_lower = cause.strip().lower()

        merged: List[Dict[str, Any]] = []
        for _, row in test_df.iterrows():
            rid = (row.get("Record_ID") or "").strip()
            narrative = (row.get("narrative") or "").strip()
            base_row = base_map.get(rid)
            llm_row = llm_map.get(rid)
            gold_row = gold_map.get(rid)

            # Fallback on-the-fly rule extraction when baseline CSV has not been generated yet.
            if base_row is None:
                base_row = {
                    "primary_cause": normalize_label(predict_primary_cause_rules(narrative), "primary_cause"),
                    "work_activity": normalize_label(extract_work_activity(narrative), "work_activity"),
                    "equipment_involved": normalize_label(extract_equipment_involved(narrative), "equipment_involved"),
                    "missing_control": normalize_label(extract_missing_control(narrative), "missing_control"),
                }

            effective_cause = (
                (llm_row.get("primary_cause") if llm_row else "")
                or base_row.get("primary_cause", "")
            ).lower()

            if q_lower and q_lower not in narrative.lower() and q_lower not in rid.lower():
                continue
            if cause_lower and cause_lower != effective_cause:
                continue

            merged.append(
                {
                    "Record_ID": rid,
                    "narrative": narrative,
                    "baseline": {f: base_row.get(f, "") for f in ANNOTATION_FIELDS},
                    "llm": {f: llm_row.get(f, "") for f in ANNOTATION_FIELDS} if llm_row else None,
                    "gold": (
                        {f: gold_row.get(f, "") for f in ANNOTATION_FIELDS}
                        if gold_row and any((gold_row.get(f) or "").strip() for f in ANNOTATION_FIELDS)
                        else None
                    ),
                }
            )

        total = len(merged)
        sliced = merged[offset : offset + limit]
        return {"total": total, "offset": offset, "limit": limit, "records": sliced}


class SafetyRequestHandler(BaseHTTPRequestHandler):
    """HTTP handler serving static assets and JSON extraction endpoints."""

    def __init__(self, *args: Any, context: SafetyAppContext, **kwargs: Any) -> None:
        self.context = context
        super().__init__(*args, **kwargs)

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, path: Path) -> None:
        if not path.is_file():
            self._send_json({"error": "Frontend asset not found."}, status=HTTPStatus.NOT_FOUND)
            return
        body = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path in {"/", "/index.html"}:
            self._send_html(STATIC_DIR / "index.html")
            return
        if parsed.path == "/api/health":
            self._send_json({"status": "ok", "model_mode": self.context.model_mode})
            return
        if parsed.path == "/api/overview":
            self._send_json(self.context.get_overview())
            return
        if parsed.path == "/api/records":
            params = parse_qs(parsed.query)
            query = params.get("q", [""])[0]
            cause = params.get("cause", [""])[0]
            try:
                offset = max(0, int(params.get("offset", ["0"])[0]))
                limit = min(100, max(1, int(params.get("limit", ["25"])[0])))
            except ValueError:
                self._send_json({"error": "Invalid pagination parameters."}, status=HTTPStatus.BAD_REQUEST)
                return
            self._send_json(
                self.context.get_records(query=query, cause=cause, offset=offset, limit=limit)
            )
            return
        self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != "/api/analyze":
            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length).decode("utf-8")
            payload = json.loads(raw_body) if raw_body else {}
            result = self.context.analyze_narrative(payload.get("narrative", ""))
            self._send_json(result)
        except ValueError as error:
            self._send_json({"error": str(error)}, status=HTTPStatus.BAD_REQUEST)
        except json.JSONDecodeError:
            self._send_json({"error": "Invalid JSON body."}, status=HTTPStatus.BAD_REQUEST)


def create_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    data_dir: Path = Path("data"),
    raw_csv: Optional[Path] = None,
) -> ThreadingHTTPServer:
    """Create a configured ThreadingHTTPServer instance."""
    context = SafetyAppContext(data_dir=data_dir, raw_csv=raw_csv)
    handler = partial(SafetyRequestHandler, context=context)
    return ThreadingHTTPServer((host, port), handler)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--raw-csv",
        type=Path,
        default=None,
        help="Optional Kaggle OSHA CSV to enable TF-IDF + LogisticRegression predictions in the UI.",
    )
    args = parser.parse_args()

    server = create_server(
        host=args.host,
        port=args.port,
        data_dir=args.data_dir,
        raw_csv=args.raw_csv,
    )
    actual_host, actual_port = server.server_address
    print(f"Site Safety Studio running at http://{actual_host}:{actual_port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
