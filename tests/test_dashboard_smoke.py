"""Local checks of the dashboard, its inputs and its rendering in Streamlit."""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from app import analysis as a, charts
from src.v2 import etl


class DashboardData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = a.load_cohort()

    def test_unknown_model_rejected_before_loading(self):
        with TemporaryDirectory() as folder:
            unknown = Path(folder) / "unknown.joblib"
            unknown.write_bytes(b"synthetic test file")
            with patch.object(a, "MODEL", unknown), patch.object(a.joblib, "load") as load:
                with self.assertRaisesRegex(ValueError, "fingerprint"):
                    a.trusted_model()
                load.assert_not_called()

    def test_source_and_kpis(self):
        old = etl.read_output(etl.HISTORICAL.read_text(encoding="utf-8"))
        pd.testing.assert_frame_equal(self.data.drop(columns="bmi_category"),
                                      old.drop(columns="bmi_category"))
        changed = self.data.bmi_category.ne(old.bmi_category)
        self.assertEqual(self.data.bmi[changed].sort_values().tolist(), [18.5, 25, 25, 30, 30])
        self.assertEqual(a.summary(self.data), {
            "Records": "1,337", "Mean charge": "$13,279", "Median charge": "$9,386",
            "Mean age": "39.2 yrs", "Mean BMI (kg/m²)": "30.7", "Smokers": "20.5%"})

    def test_combined_filters_and_export(self):
        part = a.select(self.data, (18, 40), (20, 35), smoker="yes", region="southeast",
                        sex="male", children=0)
        expected = self.data.query(
            "18 <= age <= 40 and 20 <= bmi <= 35 and smoker == 'yes' and region == 'southeast' "
            "and sex == 'male' and children == 0", engine="python")
        self.assertGreater(len(expected), 0)
        pd.testing.assert_frame_equal(part, expected)
        csv = pd.read_csv(BytesIO(a.export(part)), float_precision="round_trip")
        pd.testing.assert_frame_equal(csv, expected.reset_index(drop=True), check_dtype=False)

    def test_distributions_and_group_means(self):
        for col, step, start, end in [("age",5,18,68), ("bmi",2,15,55), ("charges",2500,0,65000)]:
            fig = charts.histogram(self.data, col, col, step, start, end, split=col=="charges")
            self.assertEqual(sum(sum(t.y) for t in fig.data), len(self.data))
            if col == "charges":
                self.assertEqual({t.name: sum(t.y) for t in fig.data},
                                 {"Smokers": 274, "Non-smokers": 1063})
        grouped = a.grouped(self.data, "smoker")
        self.assertAlmostEqual(grouped.loc["yes", "mean"] - grouped.loc["no", "mean"], 23609.57, places=2)
        fig = charts.bars(grouped.index, grouped["mean"], "Mean charge (USD)", "Group", money=True)
        self.assertEqual(fig.layout.xaxis.range[0], 0)
        np.testing.assert_allclose(fig.data[0].x, grouped["mean"])

    def test_original_model_and_residuals(self):
        model = a.trusted_model()
        report = pd.read_csv(a.ML / "model_comparison.csv").set_index("model")
        reference = report.loc["saved_v1"]
        observed = a.holdout(self.data, model, reference)
        self.assertEqual(len(observed), 268)
        self.assertAlmostEqual(observed.residual.abs().mean(), 2549.17, places=2)
        fig = charts.diagnostic(observed, residual=True)
        np.testing.assert_allclose(fig.data[0].y, observed.actual - observed.predicted)
        with self.assertRaisesRegex(ValueError, "holdout"):
            a.holdout(self.data, model, reference.copy().replace(reference.r2, 0))
        profile = dict(age=30, sex="female", bmi=25., children=0, smoker="no", region="northeast")
        estimate, alternative = a.predictions(model, profile)
        self.assertEqual(round(estimate), 5173)
        # Parallel tree aggregation can change the last few digits between calls.
        # Use the same absolute USD tolerance as the saved-versus-refit check.
        direct = model.predict(pd.DataFrame([dict(profile, smoker="yes")]))[0]
        np.testing.assert_allclose(alternative, direct, rtol=0, atol=1e-7)


class DashboardSmoke(unittest.TestCase):
    def setUp(self):
        self.app = AppTest.from_file(str(a.ROOT / "app/healthcare_app.py"), default_timeout=60)
        self.render()

    def render(self):
        self.app.run()
        self.assertFalse(self.app.exception)
        self.assertFalse(self.app.error)
        self.html = " ".join(item.proto.body for item in self.app.get("html"))

    def go(self, page):
        self.app.sidebar.radio[0].set_value(page)
        self.render()
        self.assertIn(f"<h1>{page}</h1>", self.html)

    def explained(self, count=1):
        """Each explanation needs its plain steps, its technical detail and no broken values."""
        labels = [item.label for item in self.app.expander]
        self.assertEqual(labels.count("Technical insight"), count)
        for step in ("What it shows", "What to be careful about"):
            self.assertEqual(self.html.count(f"<dt>{step}</dt>"), count)
        prose = self.html + " ".join(item.value for item in self.app.markdown)
        self.assertNotRegex(prose, r"\bnan\b|\bNone\b|\$inf")

    def test_every_view_is_explained_for_both_audiences(self):
        views = {
            "Executive overview": [(None, 4)],
            "Data exploration": [("Charges and people", 3), ("Groups and regions", 3),
                                 ("Relationships", 1), ("Data and quality", 1)],
            "Statistical insights": [("Smoking status", 2), ("BMI and smoking", 1), ("Regions", 1)],
            "Predictive modelling": [(name, 2) for name in ("Prediction errors", "Error distribution", "Subgroups",
                                                             "Feature importance", "Cross-validation")],
            "Individual prediction": [(None, 1)]}
        for page, options in views.items():
            self.go(page)
            for option, count in options:
                with self.subTest(page=page, option=option):
                    if option:
                        self.app.main.radio[0].set_value(option)
                        self.render()
                    self.explained(count)
                    self.assertIn("Questions you may have", [item.value for item in self.app.subheader])

    def test_explanations_survive_a_single_record(self):
        record = a.load_cohort().query("age == 18 and smoker == 'yes'").nlargest(1, "bmi").iloc[0]
        self.go("Data exploration")
        self.app.selectbox(key="filter_smoker").select("yes")
        self.app.slider(key="filter_age").set_range(18, 18)
        self.app.slider(key="filter_bmi").set_range(float(record.bmi), 53.13)
        self.render()
        self.assertIn("Showing 1 of 1,337", self.html)
        for option, count in [("Charges and people", 3), ("Groups and regions", 3),
                              ("Relationships", 1), ("Data and quality", 1)]:
            self.app.main.radio[0].set_value(option)
            self.render()
            self.explained(count)

    def test_overview_filters_empty_and_reset(self):
        self.assertIn("1,337", self.html)
        self.assertEqual(len(self.app.get("plotly_chart")), 2)
        self.go("Data exploration")
        self.app.selectbox(key="filter_smoker").select("yes")
        self.render()
        self.assertIn("$32,050", self.html)
        self.assertIn("100.0%", self.html)
        self.assertEqual(self.app.get("download_button")[0].proto.label, "Download 274 records as CSV")
        self.app.slider(key="filter_age").set_range(18, 18)
        self.app.slider(key="filter_bmi").set_range(52., 53.)
        self.render()
        self.assertTrue(self.app.warning)
        self.assertFalse(self.app.get("download_button"))
        self.assertFalse(self.app.get("plotly_chart"))
        self.app.main.button[0].click()
        self.render()
        self.assertIn("1,337 of 1,337", self.html)
        for option in ["Groups and regions", "Relationships", "Data and quality"]:
            self.app.main.radio[0].set_value(option)
            self.render()
        self.assertEqual(self.app.dataframe[0].value.shape, (1337, 10))

    def test_statistics_and_model_evidence(self):
        self.go("Statistical insights")
        self.assertIn("$22,191 to $25,028", self.html)
        for option in ["BMI and smoking", "Regions"]:
            self.app.main.radio[0].set_value(option)
            self.render()
        self.assertIn("0.0328", self.html)
        self.assertIn("0.0535", self.html)
        self.go("Predictive modelling")
        self.assertIn("0.8843", self.html)
        self.assertEqual(len(self.app.get("plotly_chart")), 2)
        self.app.main.radio[0].set_value("Error distribution")
        self.render()
        self.assertIn("$1,081", self.html)
        self.assertEqual(len(self.app.get("plotly_chart")), 1)
        self.app.main.radio[0].set_value("Subgroups")
        self.render()
        self.assertIn("1,063", self.html)
        for label in ["Age band", "BMI category"]:
            self.app.main.selectbox[0].select(label)
            self.render()
        self.assertTrue(self.app.warning)
        for option in ["Feature importance", "Cross-validation"]:
            self.app.main.radio[0].set_value(option)
            self.render()
        self.assertIn("Forest fold", self.html)

    def test_prediction_disclaimer_and_estimate(self):
        self.go("Individual prediction")
        self.assertIn("not an insurance quote", self.app.info[0].value)
        self.app.main.button[0].click()
        self.render()
        self.assertIn("$5,173", self.html)
        self.app.main.selectbox[2].select("yes")
        self.render()
        self.assertNotIn('class="result"', self.html)
        self.app.main.button[0].click()
        self.render()
        self.assertIn('class="result"', self.html)
        self.assertNotIn("$5,173", self.html)
