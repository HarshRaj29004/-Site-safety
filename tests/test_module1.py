import csv
import tempfile
import unittest
from pathlib import Path

from src.annotator_agreement import compare_annotations, cohen_kappa
from src.prepare_dataset import find_construction_column, is_construction_record, prepare_dataset


class PrepareDatasetTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def write_source(self, rows):
        path = self.root / "source.csv"
        with path.open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(
                output,
                fieldnames=("ID", "Final Narrative", "Primary NAICS", "Degree of Injury", "Body Part"),
            )
            writer.writeheader()
            writer.writerows(rows)
        return path

    def test_test_set_contains_only_id_and_narrative(self):
        source = self.write_source(
            [
                {
                    "ID": str(index),
                    "Final Narrative": f"Incident narrative {index}",
                    "Primary NAICS": "236115" if index % 2 == 0 else "445110",
                    "Degree of Injury": "Fatal",
                    "Body Part": "Head",
                }
                for index in range(10)
            ]
        )
        test_path, hidden_path, template_path = prepare_dataset(
            source, self.root / "processed", test_size=3
        )

        with test_path.open(encoding="utf-8", newline="") as test_file:
            test_reader = csv.DictReader(test_file)
            test_rows = list(test_reader)
            self.assertEqual(test_reader.fieldnames, ["Record_ID", "narrative"])
        self.assertEqual(len(test_rows), 3)
        self.assertTrue(all(row["Record_ID"] in {"0", "2", "4", "6", "8"} for row in test_rows))
        self.assertTrue(all("Degree of Injury" not in row for row in test_rows))

        with hidden_path.open(encoding="utf-8", newline="") as hidden_file:
            hidden_reader = csv.DictReader(hidden_file)
            hidden_rows = list(hidden_reader)
            self.assertIn("Degree of Injury", hidden_reader.fieldnames)
            self.assertIn("Body Part", hidden_reader.fieldnames)
        self.assertEqual([row["Record_ID"] for row in test_rows], [row["Record_ID"] for row in hidden_rows])

        with template_path.open(encoding="utf-8", newline="") as template_file:
            template_reader = csv.DictReader(template_file)
            template_rows = list(template_reader)
            self.assertEqual(
                template_reader.fieldnames,
                [
                    "Record_ID",
                    "narrative",
                    "primary_cause",
                    "work_activity",
                    "equipment_involved",
                    "missing_control",
                ],
            )
        self.assertTrue(all(not row["primary_cause"] for row in template_rows))

    def test_sample_is_reproducible(self):
        source = self.write_source(
            [
                {
                    "ID": str(index),
                    "Final Narrative": f"Narrative {index}",
                    "Primary NAICS": "238990",
                    "Degree of Injury": "",
                    "Body Part": "",
                }
                for index in range(8)
            ]
        )
        first = prepare_dataset(source, self.root / "first", test_size=4, random_state=7)[0].read_bytes()
        second = prepare_dataset(source, self.root / "second", test_size=4, random_state=7)[0].read_bytes()
        self.assertEqual(first, second)

    def test_fails_when_filter_leaves_too_few_records(self):
        source = self.write_source(
            [
                {
                    "ID": "1",
                    "Final Narrative": "An incident occurred",
                    "Primary NAICS": "238990",
                    "Degree of Injury": "",
                    "Body Part": "",
                }
            ]
        )
        with self.assertRaisesRegex(ValueError, "cannot select 2"):
            prepare_dataset(source, self.root / "processed", test_size=2)

    def test_detects_common_code_headers_and_excludes_non_construction_text(self):
        self.assertEqual(find_construction_column(["ID", "NAICS Code"]), "NAICS Code")
        self.assertEqual(find_construction_column(["ID", "SIC Code"]), "SIC Code")
        self.assertEqual(find_construction_column(["ID", "Primary SIC Code"]), "Primary SIC Code")
        self.assertTrue(is_construction_record("General construction", "Industry", None))
        self.assertFalse(is_construction_record("Non-construction manufacturing", "Industry", None))


class AgreementTests(unittest.TestCase):
    def test_reports_agreement_and_kappa_for_overlap(self):
        first = {
            "a": {field: "Fall from height" for field in (
                "primary_cause", "work_activity", "equipment_involved", "missing_control"
            )},
            "b": {field: "Fall from height" for field in (
                "primary_cause", "work_activity", "equipment_involved", "missing_control"
            )},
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


if __name__ == "__main__":
    unittest.main()
