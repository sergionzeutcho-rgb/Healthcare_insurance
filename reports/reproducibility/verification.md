# Phase 6 verification record

**30 December 2026 · Windows x64 · CPython 3.12.8 · pip 24.3.1**

**34 tests passed.** The cleaned data, statistical tables and model evaluation agreed with the archived results. This establishes that the project reproduces its results with the supplied data. It does not establish how the model will perform on another population.

## How to repeat the checks

Follow the [local installation instructions](../../README.md#installation--setup). The Windows [constraints file](windows-py312-constraints.txt) records the 53 installed package versions, including indirect dependencies. It accompanies [requirements.txt](../../requirements.txt). It does not store package binaries or guarantee that an index will continue to supply them.

Use a copy that includes all the following files. The baseline Git revision `0076e41` predates the local validation work. Running the tests against an incomplete checkout can produce missing imports or missing reports.

- Keep the two original CSVs under `data/v1/` and the saved `models/v1/insurance_model.joblib`. Only load the trusted project model.
- Include `src/v2/etl.py`, `src/v2/validate_models.py`, the complete `tests/` and `app/` directories and `.streamlit/config.toml`.
- Include the two statistical, four model and one quality CSV under `reports/statistical_validation/`, `reports/machine_learning_validation/` and `reports/data_quality/` respectively.
- Keep the [Phase 2 methods appendix](../statistical_validation/methodology_and_limitations.md) for the full statistical replay. The routine tests use the CSVs directly.

Use the new environment's Python from the project root. Stop if any command returns an error. Avoid running v1 training or saving notebook cells during verification.

```sh
python -m pip check
python -B -X utf8 -m unittest discover -s tests -v
python -B src/v2/etl.py
python -B src/v2/validate_models.py --check
```

For the full Phase 2 replay, copy just the Python block in the appendix to a temporary file outside the project, then run that file from the repository root using the same interpreter. Keep assertions enabled. Expect the two row counts below. No notebook execution or report regeneration is required.

## Checks performed

| Test module | Passed | What was verified |
|---|---:|---|
| [ETL](../../tests/test_etl.py) | 13 | Controlled missing values, invalid fields and files, duplicates, schema, type conversion, category and feature boundaries, deterministic exports, protection against overwrites and reference data |
| [Statistics](../../tests/test_statistical_evidence.py) | 5 | Recalculated summaries, two Welch intervals, charge correlations, regional variance check, both ANOVAs, six Holm-adjusted pairs and adjusted BMI slopes from deduplicated raw data |
| [Models](../../tests/test_validate_models.py) | 8 | Controlled training of four pipelines, encoding, prediction shape, error calculations, saved and refitted forest, validation folds, subgroup aggregation and permutation coverage |
| [Dashboard](../../tests/test_dashboard_smoke.py) | 8 | Data and chart agreement, filters, empty results, reset, CSV content, five pages, residuals, predictions, disclaimer and rejection of an unknown model before loading |

Both explicit discovery and `python -B -m unittest discover` found 34 tests in the isolated copy. Streamlit emitted bare-mode context warnings during AppTest. Browser checks from [Phase 5](../dashboard/dashboard_testing_report.md) remain separate. Phase 6 exercised the application through Streamlit's testing interface.

### Full evidence checks

| Verification | Observed result |
|---|---|
| [Data quality](../data_quality/data_validation_results.csv) | 1,338 raw rows, one repeated row removed, 1,337 rows and ten output columns. The archived audit matched. |
| [Statistical appendix](../statistical_validation/methodology_and_limitations.md) | All 752 summary rows and 73 statistical test rows matched the reference tables within the original tolerances. |
| [Model replay](../machine_learning_validation/machine_learning_validation_report.md) | All 13 model comparison rows, 40 fold rows, 88 subgroup rows and 12 feature importance rows matched. |
| Original forest | 268 test rows, R² 0.8843, MAE $2,549.17, RMSE $4,610.65, largest absolute error $19,998.83. Mean five-fold R² 0.8386. |

**Technical insight**

The statistical tests read the raw observations independently of the dashboard. The BMI check estimates both group slopes directly using an equivalent regression formula with HC3 standard errors. The tests compare small probabilities with relative tolerance and zero absolute tolerance. A tiny, non-zero probability cannot silently match zero.

**In simple terms**

The tests recalculate the figures from the records. They can catch a wrong number in a report even when the same number appears on the screen.

## Problems found during reproduction

1. **Intermittent prediction assertion.** One baseline run failed on a difference of about four trillionths of a dollar between two calls. Floating-point sums can differ slightly when trees are combined in different orders. The test now uses the existing absolute tolerance of $0.0000001 and zero relative tolerance. The model, displayed amount and evaluation rules are unchanged.
2. **Incompatible table dependency.** The first installation selected PyArrow 27. Its import required NumPy 2, and two Streamlit tests failed despite a clean pip dependency check. Pinning PyArrow 23.0.0 restored both table views with NumPy 1.26.1. The clean environment then passed pip check and all tests. This is why an application check matters alongside installation checks.
3. **Environment drift.** SciPy, statsmodels and joblib now match the versions recorded during the earlier reviews. Direct pins for unused packages were removed after checking source and notebook imports. The existing development environment still reports an unsupported XGBoost 1.7.6 package. No existing environment packages were removed. The isolated install has no XGBoost dependency.
4. **Test discovery.** Root discovery initially found zero tests. A package marker now enables standard discovery. Always check the number of tests completed.

## Boundaries

The isolated run used a fresh virtual environment and a separate local copy of the required files, including uncommitted work. After correcting PyArrow, the installed versions were captured and checked against the constraints. No remote clone, live deployment, macOS or Linux run was tested. A SHA-256 comparison confirmed that the original datasets, notebook, model, source pipelines, dashboard, historical reports, interview notes and deployment files were unchanged.
