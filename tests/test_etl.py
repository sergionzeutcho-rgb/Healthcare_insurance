"""Controlled ETL cases plus a read-only reconciliation of the bundled snapshot."""
import csv
import unittest
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from src.v2 import etl


class ControlledETL(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.source = self.root / "raw.csv"
        self.row = ["31", "female", "24.5", "0", "no", "northwest", "2500.75"]

    def write(self, *rows, header=etl.FIELDS):
        with self.source.open("w", encoding="utf-8", newline="") as f:
            csv.writer(f).writerows([header, *rows])

    def prepare(self):
        clean, checks = etl.prepare(self.source)
        report = pd.read_csv(StringIO(checks), dtype=str).set_index("check")
        return etl.read_output(clean), report

    def test_duplicates_after_standardisation_keep_first_and_order(self):
        same = ["31.0", " FEMALE ", "24.50", "0.0", " No", "NorthWest ", "2500.750"]
        other = self.row[:-1] + ["2750"]
        self.write(self.row, self.row, other, same)
        data, checks = self.prepare()
        self.assertEqual(list(data.charges), [2500.75, 2750.0])
        self.assertEqual(checks.at["input_exact_repeats", "observed"], "1")
        self.assertEqual(checks.at["normalised_duplicates_removed", "observed"], "2")

    def test_standardisation_and_types(self):
        self.write(["31.0", " MALE ", " 24.500 ", "2", " YeS ", "NorTheast", "2012.75"])
        data, _ = self.prepare()
        self.assertEqual(data.iloc[0].tolist(),
                         [31, "male", 24.5, 2, "yes", "northeast", 2012.75, "26-35", "normal", 1])
        self.assertEqual([str(t) for t in data.dtypes],
                         ["int64","string","float64","int64","string","string","float64",
                          "string","string","int64"])

    def test_missing_in_each_field_stops_before_export(self):
        for i, field in enumerate(etl.FIELDS):
            for token in [None, "  ", "nAn", "NULL", "N/A"]:
                with self.subTest(field=field, token=token):
                    row = self.row.copy()
                    row[i] = token
                    self.write(self.row, row)
                    with self.assertRaisesRegex(ValueError, f"{field}: missing value.*record: 3"):
                        etl.run(self.source, self.root / "bad_export")
                    self.assertFalse((self.root / "bad_export").exists())

    def test_nullable_string_is_never_converted_to_valid_category(self):
        df = pd.DataFrame([self.row], columns=etl.FIELDS)
        df.loc[0, "region"] = pd.NA
        with self.assertRaisesRegex(ValueError, "region: missing"):
            etl.standardise(df)

    def test_invalid_fields(self):
        invalid = {"age": ["17", "101", "25.5", "unknown"], "bmi": [0, -1, "inf", 101],
                   "children": [-1, 2.2, 6], "charges": [-1, "-inf", "abc", "1e999"],
                   "sex": ["unknown"], "smoker": ["maybe"], "region": ["other"]}
        for field, values in invalid.items():
            for value in values:
                with self.subTest(field=field, value=value):
                    row = self.row.copy()
                    row[etl.FIELDS.index(field)] = value
                    self.write(row)
                    with self.assertRaisesRegex(ValueError, field + ":"):
                        self.prepare()

    def test_features_and_all_band_edges(self):
        ages = [18,25,26,35,36,45,46,55,56,65,66,100]
        bmis = [18.49,18.5,24.99,25,29.99,30,30.01,100,22,23,24,32]
        self.write(*[[age,"female",bmi,i%2,"no","northwest",2000]
                      for i,(age,bmi) in enumerate(zip(ages,bmis))])
        with self.assertLogs(etl.LOG, level="WARNING"):
            data, checks = self.prepare()
        self.assertEqual(list(data.age_group), [a for a in
                         ["18-25","26-35","36-45","46-55","56-65","66+"] for _ in range(2)])
        self.assertEqual(list(data.bmi_category[:8]), ["underweight","normal","normal",
                         "overweight","overweight","obese","obese","obese"])
        self.assertEqual(list(data.is_parent), [0,1]*6)
        self.assertEqual(checks.at["age_outside_v1_range","status"], "REVIEW")

    def test_extreme_charge_retained_and_flagged(self):
        self.write(self.row[:-1]+[999999])
        with self.assertLogs(etl.LOG,level="WARNING") as log:
            data, report = self.prepare()
        self.assertEqual(data.charges.iloc[0],999999)
        self.assertEqual(report.at["charges_outside_v1_range","status"],"REVIEW")
        self.assertNotIn("999999", str(log.output))

    def test_schema_by_name_and_output_order(self):
        self.write(self.row[::-1], header=etl.FIELDS[::-1])
        data, _ = self.prepare()
        self.assertEqual(list(data), ["age","sex","bmi","children","smoker","region","charges",
                                      "age_group","bmi_category","is_parent"])
        self.assertEqual(data.age.iloc[0], 31)

    def test_structure_errors(self):
        for header in [etl.FIELDS[:-1], etl.FIELDS+["extra"], etl.FIELDS[:-1]+["age"]]:
            self.write(self.row, header=header)
            with self.assertRaisesRegex(ValueError,"columns|Duplicate"):
                self.prepare()
        for row in [self.row[:-1], self.row+["extra"], []]:
            self.write(row)
            with self.assertRaisesRegex(ValueError,"expected 7 fields"):
                self.prepare()
        self.write()
        with self.assertRaisesRegex(ValueError, "no data"):
            self.prepare()

    def test_file_errors(self):
        with self.assertRaisesRegex(FileNotFoundError, "Input CSV not found"):
            self.prepare()
        for text, message in [(b"", "Expected seven"), (b'"unterminated', "Malformed CSV"),
                              (bytes([255,254]), "UTF-8")]:
            self.source.write_bytes(text)
            with self.assertRaisesRegex(ValueError, message):
                self.prepare()

    def test_output_corruption_detected(self):
        self.write(self.row)
        data, _ = self.prepare()
        retained = data[etl.FIELDS].copy()
        for bad in [data.drop(columns="age_group"), data.assign(age=45),
                    data.assign(is_parent=1), data.assign(smoker=pd.NA), pd.concat([data,data])]:
            with self.assertRaises(ValueError):
                etl.validate_output(bad,retained)

    def test_export_reproducible_and_inputs_protected(self):
        self.write(self.row)
        original = self.source.read_bytes()
        a, b = self.root/"one", self.root/"two"
        etl.run(self.source,a)
        etl.run(self.source,b)
        for filename in ["insurance_clean.csv","data_validation_results.csv"]:
            self.assertEqual((a/filename).read_bytes(), (b/filename).read_bytes())
        for destination in [a, self.source, self.root]:
            with self.assertRaises(FileExistsError):
                etl.run(self.source,destination)
        self.assertEqual(self.source.read_bytes(),original)
        self.assertEqual((a/"insurance_clean.csv").read_bytes(),(b/"insurance_clean.csv").read_bytes())
        with self.assertRaisesRegex(ValueError, "output-dir"):
            etl.run(self.source)


class ReferenceSnapshot(unittest.TestCase):
    def test_bundled_data_matches_archived_evidence(self):
        etl.run()
        output, checks = etl.prepare(etl.RAW)
        self.assertEqual(etl.read_output(output).shape,(1337,10))
        report = pd.read_csv(StringIO(checks)).set_index("check")
        self.assertEqual(report.loc["bmi_labels_changed_vs_v1","observed"], "5")
        self.assertEqual(report.loc["normalised_duplicates_removed","observed"], "1")
        self.assertNotIn("REVIEW", report.status.values)


if __name__ == "__main__":
    unittest.main()
