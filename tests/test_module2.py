import csv
import json
import tempfile
import unittest
from pathlib import Path

from src.annotator_agreement import ANNOTATION_FIELDS
from src.baseline_model import run_baseline
from src.evaluate import run_evaluation, token_f1


REPO_ROOT = Path(__file__).resolve().parent.parent


class BaselineAndEvaluateTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def _write_csv(self, path: Path, fieldnames, rows):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        return path

    def test_baseline_refuses_leaked_coded_columns(self):
        leaked_test = self._write_csv(
            self.root / "leaked.csv",
            ["Record_ID", "narrative", "Degree of Injury"],
            [{"Record_ID": "1", "narrative": "Worker fell", "Degree of Injury": "Fatal"}],
        )
        with self.assertRaisesRegex(ValueError, "coded OSHA columns detected"):
            run_baseline(leaked_test, self.root / "out.csv")

    def test_baseline_rule_and_tfidf_non_test_training(self):
        test_rows = [
            {"Record_ID": "T1", "narrative": "Roofer fell from ladder without fall arrest harness while roofing."},
            {"Record_ID": "T2", "narrative": "Laborer buried in unshored trench collapse while excavating."},
            {"Record_ID": "T3", "narrative": "Electrician shocked by energized panel not locked out."},
            {"Record_ID": "T4", "narrative": "Worker struck by crane beam during steel erection."},
        ]
        test_csv = self._write_csv(self.root / "test_150.csv", ["Record_ID", "narrative"], test_rows)

        # Build a raw OSHA dataset containing both test rows (to ensure exclusion) and extra training rows.
        raw_rows = [
            {"ID": "T1", "Final Narrative": test_rows[0]["narrative"], "Primary NAICS": "238160", "Event Title": "Fall to lower level"},
            {"ID": "T2", "Final Narrative": test_rows[1]["narrative"], "Primary NAICS": "238910", "Event Title": "Excavation or trenching cave-in"},
        ]
        for i in range(40):
            if i % 2 == 0:
                raw_rows.append({
                    "ID": f"TR-{i}",
                    "Final Narrative": f"Worker fell from roof scaffold {i}",
                    "Primary NAICS": "236115",
                    "Event Title": "Fall to lower level",
                })
            else:
                raw_rows.append({
                    "ID": f"TR-{i}",
                    "Final Narrative": f"Worker struck by falling steel pipe {i}",
                    "Primary NAICS": "237310",
                    "Event Title": "Struck by falling object",
                })
        raw_csv = self._write_csv(
            self.root / "osha.csv",
            ["ID", "Final Narrative", "Primary NAICS", "Event Title"],
            raw_rows,
        )

        # Rule-based mode (no raw CSV)
        rule_out = run_baseline(test_csv, self.root / "rule_preds.csv")
        with rule_out.open(encoding="utf-8", newline="") as f:
            rule_preds = {r["Record_ID"]: r for r in csv.DictReader(f)}
        self.assertEqual(rule_preds["T1"]["primary_cause"], "fall from height")
        self.assertEqual(rule_preds["T1"]["equipment_involved"], "ladder")
        self.assertEqual(rule_preds["T1"]["missing_control"], "fall arrest harness/guardrail")
        self.assertEqual(rule_preds["T2"]["primary_cause"], "trench/collapse")
        self.assertEqual(rule_preds["T2"]["missing_control"], "trench shoring")
        self.assertEqual(rule_preds["T3"]["primary_cause"], "electrocution")
        self.assertEqual(rule_preds["T3"]["missing_control"], "lockout/tagout")

        # TF-IDF + LogReg mode trained strictly on non-test rows
        tfidf_out = run_baseline(test_csv, self.root / "tfidf_preds.csv", raw_csv=raw_csv)
        with tfidf_out.open(encoding="utf-8", newline="") as f:
            tfidf_preds = {r["Record_ID"]: r for r in csv.DictReader(f)}
        self.assertEqual(len(tfidf_preds), 4)
        self.assertEqual(tfidf_preds["T1"]["primary_cause"], "fall from height")
        self.assertEqual(tfidf_preds["T4"]["primary_cause"], "struck-by object/equipment")

    def test_evaluate_baseline_llm_and_posthoc_hidden_codes(self):
        gold_rows = [
            {
                "Record_ID": "1",
                "narrative": "Roofer fell from ladder without harness.",
                "primary_cause": "Fall from height",
                "work_activity": "roofing",
                "equipment_involved": "ladder",
                "missing_control": "fall arrest harness/guardrail",
            },
            {
                "Record_ID": "2",
                "narrative": "Worker struck by forklift.",
                "primary_cause": "Struck-by object/equipment",
                "work_activity": "material handling",
                "equipment_involved": "forklift",
                "missing_control": "spotter/exclusion zone",
            },
        ]
        gold_csv = self._write_csv(
            self.root / "gold.csv",
            ["Record_ID", "narrative", *ANNOTATION_FIELDS],
            gold_rows,
        )
        baseline_csv = self._write_csv(
            self.root / "baseline.csv",
            ["Record_ID", *ANNOTATION_FIELDS],
            [
                {
                    "Record_ID": "1",
                    "primary_cause": "fall from height",
                    "work_activity": "roofing",
                    "equipment_involved": "ladder",
                    "missing_control": "not stated",
                },
                {
                    "Record_ID": "2",
                    "primary_cause": "other",
                    "work_activity": "material handling",
                    "equipment_involved": "forklift",
                    "missing_control": "not stated",
                },
            ],
        )
        llm_csv = self._write_csv(
            self.root / "llm.csv",
            ["Record_ID", *ANNOTATION_FIELDS],
            [
                {
                    "Record_ID": "1",
                    "primary_cause": "Fall from height",
                    "work_activity": "roofing installation",
                    "equipment_involved": "ladder",
                    "missing_control": "fall arrest harness/guardrail",
                },
                {
                    "Record_ID": "2",
                    "primary_cause": "Struck-by object/equipment",
                    "work_activity": "material handling",
                    "equipment_involved": "forklift",
                    "missing_control": "spotter/exclusion zone",
                },
            ],
        )
        hidden_csv = self._write_csv(
            self.root / "hidden_codes.csv",
            ["Record_ID", "Event Title"],
            [
                {"Record_ID": "1", "Event Title": "Fall to lower level"},
                {"Record_ID": "2", "Event Title": "Struck by powered vehicle"},
            ],
        )

        report_csv, per_class_csv = run_evaluation(
            gold_csv,
            baseline_csv=baseline_csv,
            llm_csv=llm_csv,
            hidden_codes_csv=hidden_csv,
            output_csv=self.root / "evaluation_report.csv",
        )
        self.assertTrue(report_csv.is_file())
        self.assertIsNotNone(per_class_csv)
        self.assertTrue(per_class_csv.is_file())

        with report_csv.open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 8)
        llm_cause = next(r for r in rows if r["model"] == "llm" and r["field"] == "primary_cause")
        self.assertEqual(float(llm_cause["exact_match_pct"]), 100.0)
        self.assertEqual(float(llm_cause["macro_f1_or_token_f1"]), 1.0)
        self.assertAlmostEqual(token_f1("roofing installation", "roofing"), 2 / 3)

    def test_colab_notebook_is_valid_json_and_checks_leakage(self):
        nb_path = REPO_ROOT / "notebooks" / "01_colab_llm_extraction.ipynb"
        self.assertTrue(nb_path.is_file())
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        full_src = "\n".join("".join(c["source"]) for c in nb["cells"])
        self.assertIn("test_150.csv", full_src)
        self.assertIn("llm_predictions.csv", full_src)
        self.assertIn("Zero-leakage check", full_src)


if __name__ == "__main__":
    unittest.main()
