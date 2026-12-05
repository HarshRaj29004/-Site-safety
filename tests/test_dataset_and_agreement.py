import csv
import tempfile
import unittest
from pathlib import Path

from src.annotator_agreement import (
    ANNOTATION_FIELDS,
    cohen_kappa,
    compare_annotations,
    normalize_label,
    read_annotations,
)
from src.prepare_dataset import (
    find_construction_column,
    is_construction_record,
    prepare_dataset,
)


REPO_ROOT = Path(__file__).resolve().parent.parent


class PrepareDatasetTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def write_source(self, rows, fieldnames=None, encoding="utf-8"):
        path = self.root / "source.csv"
        if fieldnames is None:
            fieldnames = (
                "ID",
                "Final Narrative",
                "Primary NAICS",
                "Hospitalized",
                "Amputation",
                "Part of Body Title",
                "Event Title",
                "Degree of Injury",
                "Body Part",
                "construction_end_use",
                "Event",
                "Nature",
            )
        with path.open("w", encoding=encoding, newline="") as output:
            writer = csv.DictWriter(output, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        return path

    def test_strips_coded_columns_and_creates_annotation_splits(self):
        rows = [
            {
                "ID": f"REC-{index}",
                "Final Narrative": f"Worker fell from ladder on site {index}",
                "Primary NAICS": "236115" if index % 2 == 0 else "445110",
                "Hospitalized": "1",
                "Amputation": "0",
                "Part of Body Title": "Head",
                "Event Title": "Fall to lower level",
                "Degree of Injury": "Hospitalized",
                "Body Part": "Head",
                "construction_end_use": "Commercial building",
                "Event": "Fall",
                "Nature": "Fracture",
            }
            for index in range(400)
        ]
        source = self.write_source(rows)
        processed_dir = self.root / "data" / "processed"
        test_path, hidden_path, ann1_path, ann2_path = prepare_dataset(
            source, processed_dir, test_size=150, overlap_size=50, random_state=42
        )

        self.assertEqual(test_path.name, "test_150.csv")
        self.assertEqual(hidden_path.name, "test_150_hidden_codes.csv")
        self.assertEqual(ann1_path, self.root / "data" / "annotations" / "annotator_1_150.csv")
        self.assertEqual(ann2_path, self.root / "data" / "annotations" / "annotator_2_50.csv")

        with test_path.open(encoding="utf-8", newline="") as test_file:
            test_reader = csv.DictReader(test_file)
            test_rows = list(test_reader)
            self.assertEqual(test_reader.fieldnames, ["Record_ID", "narrative"])
        self.assertEqual(len(test_rows), 150)

        with hidden_path.open(encoding="utf-8", newline="") as hidden_file:
            hidden_reader = csv.DictReader(hidden_file)
            hidden_rows = list(hidden_reader)
            for coded_col in (
                "Primary NAICS",
                "Hospitalized",
                "Amputation",
                "Part of Body Title",
                "Event Title",
                "Degree of Injury",
                "Body Part",
                "construction_end_use",
                "Event",
                "Nature",
            ):
                self.assertIn(coded_col, hidden_reader.fieldnames)
                self.assertTrue(all(coded_col not in r for r in test_rows))
        self.assertEqual(
            [row["Record_ID"] for row in test_rows],
            [row["Record_ID"] for row in hidden_rows],
        )

        expected_ann_headers = ["Record_ID", "narrative", *ANNOTATION_FIELDS]
        with ann1_path.open(encoding="utf-8", newline="") as f1:
            r1 = csv.DictReader(f1)
            rows1 = list(r1)
            self.assertEqual(r1.fieldnames, expected_ann_headers)
        with ann2_path.open(encoding="utf-8", newline="") as f2:
            r2 = csv.DictReader(f2)
            rows2 = list(r2)
            self.assertEqual(r2.fieldnames, expected_ann_headers)

        self.assertEqual(len(rows1), 150)
        self.assertEqual(len(rows2), 50)
        self.assertTrue({r["Record_ID"] for r in rows2}.issubset({r["Record_ID"] for r in rows1}))
        self.assertTrue(all(not r["primary_cause"] for r in rows1))
        self.assertTrue(all(not r["primary_cause"] for r in rows2))

    def test_auto_detects_kaggle_event_description_and_cp1252(self):
        fieldnames = ("UPA", "Event Description", "Primary NAICS", "Hospitalized", "Amputation")
        rows = [
            {
                "UPA": f"U-{i}",
                "Event Description": f"Worker struck by rebar—site {i}" if i < 6 else "",
                "Primary NAICS": "238990",
                "Hospitalized": "1",
                "Amputation": "0",
            }
            for i in range(7)
        ]
        source = self.write_source(rows, fieldnames=fieldnames, encoding="cp1252")
        test_path, hidden_path, ann1_path, ann2_path = prepare_dataset(
            source, self.root / "processed", test_size=4, overlap_size=2, random_state=42
        )
        with test_path.open(encoding="utf-8", newline="") as f:
            test_rows = list(csv.DictReader(f))
        self.assertEqual(len(test_rows), 4)
        self.assertTrue(all(r["narrative"] for r in test_rows))
        self.assertTrue(hidden_path.exists() and ann1_path.exists() and ann2_path.exists())

    def test_sample_is_reproducible(self):
        source = self.write_source(
            [
                {
                    "ID": str(index),
                    "Final Narrative": f"Narrative {index}",
                    "Primary NAICS": "238990",
                    "Hospitalized": "0",
                    "Amputation": "0",
                    "Part of Body Title": "",
                    "Event Title": "",
                    "Degree of Injury": "",
                    "Body Part": "",
                    "construction_end_use": "",
                    "Event": "",
                    "Nature": "",
                }
                for index in range(12)
            ]
        )
        first = prepare_dataset(source, self.root / "first", test_size=6, overlap_size=3, random_state=42)
        second = prepare_dataset(source, self.root / "second", test_size=6, overlap_size=3, random_state=42)
        for p1, p2 in zip(first, second):
            self.assertEqual(p1.read_bytes(), p2.read_bytes())

    def test_fails_when_filter_leaves_too_few_records(self):
        source = self.write_source(
            [
                {
                    "ID": "1",
                    "Final Narrative": "An incident occurred",
                    "Primary NAICS": "238990",
                    "Hospitalized": "0",
                    "Amputation": "0",
                    "Part of Body Title": "",
                    "Event Title": "",
                    "Degree of Injury": "",
                    "Body Part": "",
                    "construction_end_use": "",
                    "Event": "",
                    "Nature": "",
                }
            ]
        )
        with self.assertRaisesRegex(ValueError, "cannot select 2"):
            prepare_dataset(source, self.root / "processed", test_size=2)

    def test_detects_common_code_headers_and_excludes_non_construction_text(self):
        self.assertEqual(find_construction_column(["ID", "NAICS Code"]), "NAICS Code")
        self.assertEqual(find_construction_column(["ID", "SIC Code"]), "SIC Code")
        self.assertEqual(find_construction_column(["ID", "Primary SIC Code"]), "Primary SIC Code")
        self.assertTrue(is_construction_record("236220", "Primary NAICS", None))
        self.assertFalse(is_construction_record("445110", "Primary NAICS", None))
        self.assertTrue(is_construction_record("General construction", "Industry", None))
        self.assertFalse(is_construction_record("Non-construction manufacturing", "Industry", None))


class AgreementTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_text_normalization_and_canonical_mapping(self):
        self.assertEqual(normalize_label("  Fall_From_Height. ", "primary_cause"), "fall from height")
        self.assertEqual(normalize_label("Struck-By Object / Equipment", "primary_cause"), "struck-by object/equipment")
        self.assertEqual(normalize_label("LOTO", "missing_control"), "lockout/tagout")
        self.assertEqual(normalize_label("Lockout / Tagout ", "missing_control"), "lockout/tagout")
        self.assertEqual(normalize_label("N/A", "equipment_involved"), "not stated")

    def test_reports_agreement_and_kappa_for_50_record_overlap(self):
        ann1_path = self.root / "annotator_1_150.csv"
        ann2_path = self.root / "annotator_2_50.csv"

        with ann1_path.open("w", encoding="utf-8", newline="") as f1:
            w1 = csv.DictWriter(f1, fieldnames=["Record_ID", "narrative", *ANNOTATION_FIELDS])
            w1.writeheader()
            for i in range(150):
                w1.writerow(
                    {
                        "Record_ID": f"R{i}",
                        "narrative": f"Narrative {i}",
                        "primary_cause": "Fall from height" if i % 2 == 0 else "Electrocution",
                        "work_activity": "Roofing installation" if i % 2 == 0 else "Electrical wiring",
                        "equipment_involved": "Ladder" if i % 2 == 0 else "N/A",
                        "missing_control": "Fall arrest harness/guardrail" if i % 2 == 0 else "Lockout/Tagout",
                    }
                )

        with ann2_path.open("w", encoding="utf-8", newline="") as f2:
            w2 = csv.DictWriter(f2, fieldnames=["Record_ID", "narrative", *ANNOTATION_FIELDS])
            w2.writeheader()
            for i in range(50):
                w2.writerow(
                    {
                        "Record_ID": f"R{i}",
                        "narrative": f"Narrative {i}",
                        "primary_cause": "  fall_from_height " if i % 2 == 0 else "electrical",
                        "work_activity": "roofing  installation." if i % 2 == 0 else "electrical wiring",
                        "equipment_involved": "ladder" if i % 2 == 0 else "Not Stated",
                        "missing_control": "fall protection" if i % 2 == 0 else "LOTO",
                    }
                )

        report = compare_annotations(
            read_annotations(ann1_path),
            read_annotations(ann2_path),
            expected_overlap=50,
        )
        self.assertEqual(len(report), 4)
        for row in report:
            self.assertEqual(row["n"], 50)
            self.assertEqual(row["percent_agreement"], 100.0)
            self.assertEqual(row["cohen_kappa"], 1.0)

    def test_kappa_zero_for_chance_agreement(self):
        first = {
            "a": {field: "Fall from height" for field in ANNOTATION_FIELDS},
            "b": {field: "Fall from height" for field in ANNOTATION_FIELDS},
        }
        second = {
            "a": dict(first["a"]),
            "b": {**first["b"], "primary_cause": "Struck-by object/equipment"},
        }
        report = compare_annotations(first, second, expected_overlap=2)
        self.assertEqual(report[0]["percent_agreement"], 50.0)
        self.assertEqual(report[0]["cohen_kappa"], 0.0)
        self.assertEqual(report[1]["cohen_kappa"], 1.0)

    def test_requires_exact_overlap(self):
        with self.assertRaisesRegex(ValueError, "Expected 50 shared records"):
            compare_annotations({}, {}, expected_overlap=50)

    def test_labelling_guide_location(self):
        self.assertTrue((REPO_ROOT / "data" / "annotations" / "labelling_guide.md").is_file())
        self.assertFalse((REPO_ROOT / "labelling_guide.md").exists())


if __name__ == "__main__":
    unittest.main()
