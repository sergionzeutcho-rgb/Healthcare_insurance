"""Check the statistics quoted in the dashboard against the original observations."""
from itertools import combinations
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.formula.api import ols
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.oneway import anova_oneway


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/statistical_validation"


class StatisticalEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raw = pd.read_csv(ROOT / "data/v1/raw/insurance.csv")
        cls.data = raw.drop_duplicates().reset_index(drop=True)
        cls.descriptions = pd.read_csv(
            REPORT / "verified_statistics.csv", float_precision="round_trip"
        ).set_index(["section", "group", "variable", "metric"], verify_integrity=True)
        cls.results = pd.read_csv(
            REPORT / "statistical_test_results.csv", float_precision="round_trip"
        ).set_index(["section", "method", "term"], verify_integrity=True)

    def check_result(self, section, method, term, **calculated):
        row = self.results.loc[(section, method, term)]
        for field, value in calculated.items():
            with self.subTest(section=section, method=method, term=term, field=field):
                # An absolute tolerance would let zero match very small p-values.
                np.testing.assert_allclose(row[field], value, rtol=1e-8, atol=0, equal_nan=False)

    def test_descriptions_and_smoking_groups(self):
        samples = [("v1", "all", self.data[field]) for field in ("age", "bmi", "children", "charges")]
        samples.extend(("charges_by_smoker", key, part.charges)
                       for key, part in self.data.groupby("smoker"))
        for section, group, series in samples:
            for metric, value in series.describe().items():
                key = (section, group, series.name, metric)
                with self.subTest(key=key):
                    row = self.descriptions.loc[key]
                    self.assertEqual(row.n, len(series))
                    np.testing.assert_allclose(row.value, value, rtol=1e-10, atol=0)

    def test_welch_differences_and_intervals(self):
        for field in ("charges", "bmi"):
            yes = self.data.loc[self.data.smoker == "yes", field]
            no = self.data.loc[self.data.smoker == "no", field]
            result = stats.ttest_ind(yes, no, equal_var=False)
            interval = result.confidence_interval(confidence_level=0.95)
            self.check_result("smoking", "Welch", field + " yes - no",
                              n=len(self.data), estimate=yes.mean() - no.mean(),
                              statistic=result.statistic, df1=result.df, p_value=result.pvalue,
                              ci95_low=interval.low, ci95_high=interval.high)

    def test_charge_correlations(self):
        for field in ("age", "bmi", "children"):
            for name, method in [("Pearson", stats.pearsonr), ("Spearman", stats.spearmanr)]:
                coefficient, p = method(self.data[field], self.data.charges)
                self.check_result("all pairs", name, field + " vs charges",
                                  n=len(self.data), estimate=coefficient, p_value=p)

    def test_regional_sensitivity_and_adjusted_pairs(self):
        groups = {name: part.charges for name, part in self.data.groupby("region")}
        self.assertEqual(len(groups), 4)
        tests = {
            "Classical ANOVA": stats.f_oneway(*groups.values()),
            "Brown-Forsythe variance": stats.levene(*groups.values(), center="median"),
            "Welch ANOVA": anova_oneway(list(groups.values()), use_var="unequal"),
        }
        for method, result in tests.items():
            self.check_result("region", method, "charges", n=len(self.data),
                              statistic=result.statistic, p_value=result.pvalue)
        pairs = list(combinations(groups, 2))
        p_values = [stats.ttest_ind(groups[a], groups[b], equal_var=False).pvalue for a, b in pairs]
        adjusted = multipletests(p_values, method="holm")[1]
        for (a, b), p, corrected in zip(pairs, p_values, adjusted):
            self.check_result("region pairs", "Welch", f"{a} - {b}", p_value=p, p_holm=corrected)

    def test_adjusted_bmi_slopes(self):
        # Estimate the two slopes directly, equivalent to the archived interaction contrast.
        base = "charges ~ age + C(sex) + children + C(region) + C(smoker)"
        additive = ols(base + " + bmi", self.data).fit()
        self.check_result("additive", "OLS", "bmi", estimate=additive.params["bmi"],
                          p_value=additive.pvalues["bmi"])
        fit = ols(base + " + C(smoker):bmi", self.data).fit(cov_type="HC3", use_t=True)
        for status in ("no", "yes"):
            term = f"C(smoker)[{status}]:bmi"
            low, high = fit.conf_int().loc[term]
            self.check_result("interaction HC3", "BMI slope", "smoker=" + status,
                              estimate=fit.params[term], p_value=fit.pvalues[term],
                              ci95_low=low, ci95_high=high)
