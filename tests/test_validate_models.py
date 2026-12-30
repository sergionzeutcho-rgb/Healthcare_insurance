"""Regression checks for Phase 3. Run with python -B -m unittest discover -s tests."""
import unittest

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.v2 import validate_models as v


class CalculationTests(unittest.TestCase):
    def test_comparison_pipelines_on_controlled_data(self):
        # Use synthetic rows to exercise fitting independently of the saved model.
        x = pd.DataFrame([
            [22, "female", 20.0, 0, "no", "northeast"],
            [31, "male", 29.5, 2, "no", "northwest"],
            [44, "female", 32.0, 1, "yes", "southeast"],
            [57, "male", 25.0, 0, "yes", "southwest"],
        ], columns=v.FEATURES)
        y = np.array([1000., 3000., 6000., 10000.])
        profiles = x.iloc[:2].assign(age=[28, 35])
        for name in v.MODELS:
            with self.subTest(model=name):
                pipeline = v.build(name).fit(x, y)
                prediction = pipeline.predict(profiles)
                self.assertEqual(prediction.shape, (2,))
                self.assertTrue(np.isfinite(prediction).all())
                self.assertEqual(list(pipeline.feature_names_in_), v.FEATURES)
                self.assertNotIn("charges", pipeline.feature_names_in_)
                if name == "dummy_mean":
                    np.testing.assert_allclose(prediction, y.mean())

    def test_error_sign_and_large_errors(self):
        scores = v.metrics([10, 20, 30], [11, 19, 15])
        self.assertEqual(scores["mean_residual_usd"], 5)
        self.assertAlmostEqual(scores["mae_usd"], 17 / 3)
        self.assertAlmostEqual(scores["rmse_usd"], np.sqrt(227 / 3))
        self.assertEqual(scores["max_abs_usd"], 15)
        self.assertAlmostEqual(scores["r2"], 1 - 227 / 200)
        self.assertTrue(np.isnan(v.metrics([1, 1], [1, 2])["r2"]))
        with self.assertRaises(ValueError):
            v.metrics([1, 2], [1, np.nan])

    def test_bmi_boundaries_leave_historical_columns_alone(self):
        frame = pd.DataFrame(dict(age=[18, 25, 26, 64], bmi=[18.4, 18.5, 25, 30],
                                  smoker=["no"] * 4))
        original = frame.copy()
        groups = v.strata(frame)
        self.assertEqual(list(groups.bmi), ["underweight", "normal", "overweight", "obese"])
        self.assertEqual(list(groups.age_years), ["18-25", "18-25", "26-35", "56-65"])
        pd.testing.assert_frame_equal(frame, original)

    def test_encoder_fitted_only_on_training_levels(self):
        x = pd.DataFrame([[20, "female", 20, 0, "no", "northwest"],
                          [40, "male", 30, 1, "yes", "southwest"]], columns=v.FEATURES)
        pipe = v.build("dummy_mean").fit(x, [100., 300.])
        np.testing.assert_allclose(pipe.predict(x.assign(region="unseen")), 200)
        self.assertNotIn("unseen", pipe[0].named_transformers_["cat"].categories_[2])
        self.assertNotIn("charges", pipe.feature_names_in_)

    def test_bootstrap_pairs_identical_cases(self):
        y = np.arange(5)
        self.assertEqual(v.paired_gain(y, y, y + 2), (2., 2., 2.))


class ValidationEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df, cls.saved = v.inputs()
        cls.summary = pd.read_csv(v.REPORT / "model_comparison.csv").set_index(["model", "sample"])

    def test_saved_and_fresh_predictions(self):
        train, test = train_test_split(self.df.index, test_size=.2, random_state=42)
        x, y = self.df[v.FEATURES], self.df.charges
        self.assertEqual(v.overlap(x, train, test).sum(), 2)
        original = self.saved.predict(x.loc[test])
        fresh = v.build("random_forest").fit(x.loc[train], y.loc[train])
        np.testing.assert_allclose(original, fresh.predict(x.loc[test]), rtol=0, atol=1e-7)
        result = v.metrics(y.loc[test], original)
        for key, target, places in [("r2", .8843, 4), ("mae_usd", 2549.17, 2),
                                     ("rmse_usd", 4610.65, 2), ("max_abs_usd", 19998.83, 2)]:
            self.assertAlmostEqual(result[key], target, places)
        self.assertAlmostEqual(self.summary.loc[("random_forest", "v1_full_oof"), "fold_mean_r2"],
                               .8386, 4)

    def test_fold_aggregation_and_subgroups(self):
        folds = pd.read_csv(v.REPORT / "cross_validation_results.csv")
        groups = pd.read_csv(v.REPORT / "subgroup_performance.csv")
        self.assertEqual(len(folds), 40)
        self.assertEqual(len(groups), 88)
        for (model, scheme), block in folds.groupby(["model", "scheme"]):
            self.assertEqual(list(block.fold), list(range(1, 6)))
            row = self.summary.loc[(model, scheme + "_oof")]
            self.assertEqual(block.n.sum(), row.n)
            self.assertAlmostEqual(block.r2.mean(), row.fold_mean_r2)
            self.assertAlmostEqual(np.average(block.mae_usd, weights=block.n), row.mae_usd)
        for (model, sample, _), block in groups.groupby(["model", "sample", "grouping"]):
            row = self.summary.loc[(model, sample)]
            self.assertEqual(block.n.sum(), row.n)
            self.assertAlmostEqual(np.average(block.mae_usd, weights=block.n), row.mae_usd)
            self.assertAlmostEqual(np.sqrt(np.average(block.rmse_usd**2, weights=block.n)), row.rmse_usd)

    def test_permutation_coverage(self):
        importance = pd.read_csv(v.REPORT / "feature_importance.csv")
        self.assertEqual(set(importance.model), {"random_forest", "gradient_boosting"})
        for _, rows in importance.groupby("model"):
            self.assertCountEqual(rows.feature, v.FEATURES)
            self.assertTrue((rows.repeats == v.REPEATS).all())


if __name__ == "__main__":
    unittest.main()
