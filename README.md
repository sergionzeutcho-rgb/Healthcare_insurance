# Healthcare Insurance Analytics

How do insurance charges vary across groups, and how reliably can we estimate a charge for one person? I analysed **1,337 records** in Python and built a Streamlit dashboard to show both the patterns and the uncertainty behind them.

[Open the hosted dashboard](https://healthcare-insurance-analysis-458367d6f53e.herokuapp.com/) · [Run locally](#installation--setup) · [Review the statistics](#statistical-findings) · [Compare models](#predictive-modelling) · [Verify the results](#reproduce-the-results)

## Findings at a glance

| Question | Finding | What it means |
|---|---|---|
| What was a typical charge? | Median **$9,386** and mean **$13,279** | A few large charges pulled the mean up. Half the records fell below about $9,386. |
| Which comparison stood out? | Smokers averaged **$23,610 more** than non-smokers. | The sample shows a large difference. It cannot tell us what someone would save by quitting. |
| Did charges differ by region? | The highest and lowest regional averages differed by **$2,388**. | The strength of the evidence depended on how the test handled unequal variation within regions. |
| How useful was the Random Forest? | Average absolute error was **39% lower** than for linear regression on the same test records. | The forest improved the average prediction, yet 19 of 268 estimates missed by more than $10,000. |

All amounts are in US dollars (USD). The data describe recorded charges. The period covered by each charge is unknown. [Statistical evidence](reports/statistical_validation/statistical_validation_report.md) · [Model evaluation](reports/machine_learning_validation/machine_learning_validation_report.md)

## Skills demonstrated

- **Data quality assurance** — [Python and pandas checks](src/v2/etl.py) validate the schema, reconcile duplicate records and test category boundaries.
- **Statistical judgement** — [Sensitivity analysis](#regional-sensitivity-analysis) shows how unequal variation affects a regional comparison. [Interaction modelling](#age-bmi-and-charges) checks whether a single BMI slope describes both smoking groups.
- **Predictive modelling** — [Scikit-learn pipelines](src/v2/validate_models.py) compare a Random Forest with three alternatives on the same records and examine errors by subgroup.
- **Visual communication** — [Streamlit and Plotly](reports/dashboard/dashboard_design_decisions.md) pair interactive comparisons with plain-English findings and expandable methods.
- **Reproducibility** — [Automated tests](tests/) check the data, statistics, model predictions and dashboard against saved evidence.

## Dashboard

**Last checked 30 December 2026.** The hosted app returned HTTP 200 and all five pages passed a Chromium smoke test. [Verification details and limitations](reports/final_audit/final_repository_audit.md#deployment-status)

![Executive overview of 1,337 records showing the distribution of charges and the smoking group comparison](reports/dashboard/screenshots/overview.png)

**Try the comparison.** In **Data exploration**, set **Smoker status** to **Yes**. The count changes to 274 and the mean charge to about $32,050. The charts, data table and CSV download use that same selection. Choose **Reset filters** to restore all records.

Then open **Statistical insights → Regions**. The formal tests use the full sample. Expand **Technical insight** to see why two reasonable tests lead to different decisions at the 5% threshold.

| Dashboard page | What to examine |
|---|---|
| [Executive overview](reports/dashboard/screenshots/overview.png) | Compare the mean and median with the long tail of high charges. |
| [Data exploration](reports/dashboard/screenshots/exploration.png) | Filter by age, BMI, sex, smoking status, region or number of children. Check group sizes before comparing averages. |
| [Statistical insights](reports/dashboard/screenshots/regions.png) | Read the confidence interval for the smoking difference, examine BMI by group and compare the regional tests. |
| [Predictive modelling](reports/dashboard/screenshots/model.png) | Compare four methods, inspect individual errors and check performance across groups and validation folds. |
| [Individual prediction](reports/dashboard/screenshots/prediction.png) | Enter a fictional profile to see the original model's estimate. It cannot provide an insurance quote. |

<details>
<summary>View the regional sensitivity check and model diagnostics</summary>

![Regional mean charges and the classical and Welch ANOVA results on either side of the 5% threshold](reports/dashboard/screenshots/regions.png)

![Model comparison with actual versus predicted charges and signed errors for the original Random Forest](reports/dashboard/screenshots/model.png)

</details>

Each chart or result has an **In simple terms** guide: how to read it, what it shows and what to be careful about. An expandable **Technical insight** gives the method, assumptions, result and limits. Every page ends with answers to likely questions. Look for **Validated dataset · v2** and **Original prediction model · v1** in the overview sidebar. See the [dashboard guide](reports/dashboard/dashboard_design_decisions.md) and [visualisation review](reports/dashboard/visualisation_quality_review.md).

## Project scope and provenance

I completed the original data preparation, exploration, statistical analysis, Random Forest training, Streamlit development and deployment for Code Institute's Data Analytics Capstone Project 2. I used GitHub Copilot for development assistance and took responsibility for the analytical decisions and implementation.

The [original notebook](jupyter_notebooks/Healthcare_insurance.ipynb), [training script](src/v1/train.py) and [saved model](models/v1/insurance_model.joblib) preserve that work. References to earlier README and dashboard line numbers in the validation reports refer to Git revision `0076e41`.

The subsequent **AI-assisted review** added the following work in stages.

| Stage | What changed |
|---|---|
| [Statistical validation](reports/statistical_validation/statistical_validation_report.md) | Reproduced the original tests and added sensitivity checks, including Welch ANOVA and the BMI–smoking interaction. |
| [Model comparison](reports/machine_learning_validation/machine_learning_validation_report.md) | Compared the original forest against a training-mean baseline, linear regression and Gradient Boosting. The saved predictor stayed in place. |
| [ETL improvements](reports/data_quality/data_quality_assessment.md) | Added explicit checks and corrected five BMI category labels while retaining the source measurements. |
| [Dashboard revision](reports/dashboard/dashboard_design_decisions.md) | Reorganised the analysis into five pages, separated filter scope from formal tests and showed the size of prediction errors. |
| [Reproducibility](reports/reproducibility/verification.md) | Verified the project in an isolated Windows environment and documented the dependencies and 34 tests. |

The five-page version was developed and checked locally before the Heroku release of `42baef6`. Earlier reports describe the deployment status at the time of each review. The [final audit](reports/final_audit/final_repository_audit.md) records the subsequent live check and GitHub Actions setup.

### Dataset

The original project cites the [Healthcare Insurance dataset on Kaggle](https://www.kaggle.com/datasets/willianoliveiragibin/healthcare-insurance). All results here use the [bundled raw CSV](data/v1/raw/insurance.csv). Reproduction requires no Kaggle account or data download.

| Field | Meaning and observed values |
|---|---|
| `age` | Age in years, 18–64 |
| `sex` | Recorded categories `female` and `male` |
| `bmi` | Body mass index, 15.96–53.13 kg/m² |
| `children` | Recorded number of children, 0–5 |
| `smoker` | Recorded smoking status, `yes` or `no` |
| `region` | Northeast, Northwest, Southeast or Southwest |
| `charges` | Prediction target, $1,121.87 to $63,770.43 |

The source files give no unique person identifier, collection dates or details of how the sample was selected. They do not establish that every row represents a different person, that the sample represents a wider population or that the records relate to a particular insurer. The insurance company scenario is an educational case study.

## Data preparation and architecture

1. **Extract.** The [v2 ETL script](src/v2/etl.py) checks the input fingerprint for the bundled source, validates the seven fields and reads 1,338 rows.
2. **Transform.** It checks numeric values, standardises category labels and rejects missing or invalid inputs. The source had no missing cells. Removing one exact repeat left 1,337 records in their original order. High charges were retained.
3. **Validate and load.** It derives `age_group`, `bmi_category` and `is_parent`, then checks the ten-column output after writing and reading CSV text in memory. The dashboard compares the audit with the [saved quality checks](reports/data_quality/data_validation_results.csv). A separate export is optional.

**Why v2 is compatible with the original analysis.** Five BMI values exactly at 18.5, 25 or 30 moved into the band beginning at that threshold. The other nine columns match the [v1 processed file](data/v1/processed/insurance_clean.csv) in order. The model uses numeric BMI, so those label changes leave predictions unchanged. [Quality assessment](reports/data_quality/data_quality_assessment.md) · [ETL methodology](reports/data_quality/etl_methodology.md)

| Component | Responsibility |
|---|---|
| [Original scripts](src/v1/) and [notebook](jupyter_notebooks/Healthcare_insurance.ipynb) | Document the first analysis, transformations and model training. |
| [Validation scripts](src/v2/) | Reproduce the cleaned data and compare estimators without replacing original files. |
| [Reports](reports/) | Store the statistical tests, model comparisons, data checks and dashboard evidence. |
| [Streamlit entry point](app/healthcare_app.py), [calculations](app/analysis.py) and [charts](app/charts.py) | Assemble the five pages from validated v2 data, archived results and the original v1 predictor. |
| [Tests](tests/) | Exercise controlled examples and compare results with the project evidence. |

## Statistical findings

### Smoking status and charges

The 274 smoker records averaged **$32,050.23**, compared with **$8,440.66** for the 1,063 non-smoker records. The unadjusted difference was **$23,609.57**, with a 95% confidence interval of **$22,190.79 to $25,028.35**.

Welch's two-sided t-test allows the groups to have different sizes and variances (*p* < 0.001). The dollar gap describes the size of the association. The interval describes uncertainty about the difference in group means under the test assumptions. It gives no estimate of how an individual's charge would change after quitting.

### Age, BMI and charges

Age had a stronger straight-line association with charges (Pearson *r* = 0.2983) than BMI (*r* = 0.1984) or number of children (*r* = 0.0674). These comparisons consider each field separately.

The original multiple linear regression estimated **$339.25 per BMI unit** after accounting for age, sex, children, smoking status and region. That model assumed one slope for both groups. The later exploratory regression found a much steeper association among smokers. For non-smokers the interval includes zero, so the direction is less certain.

| Term in the interaction model | Adjusted estimate (USD per BMI unit) | HC3 standard error | 95% confidence interval |
|---|---:|---:|---:|
| Main BMI coefficient · non-smoker slope | $23.58 | $22.59 | −$20.74 to $67.89 |
| BMI × smoking interaction · difference in slopes | $1,443.07 | $63.29 | $1,318.91 to $1,567.23 |
| Smoker slope · sum of the two coefficients | $1,466.65 | $60.78 | $1,347.42 to $1,585.87 |

The interaction measures how much the BMI slope differs between groups. It is separate from the gap in mean charges. These are comparisons across records, and unmeasured differences such as medical history could influence the results. The data cannot tell us how an individual's charges would change after gaining or losing weight.

<details>
<summary>How the slopes and confidence intervals were calculated</summary>

Let `B = BMI − 30` and let `S` be 0 for non-smokers and 1 for smokers. The model includes `B`, `S` and `B × S`, plus age, sex, children, region and an intercept. Centring BMI at 30 makes the smoking coefficient a comparison at BMI 30. It imposes no threshold.

The slope is `β_B + S × β_interaction`. For non-smokers the interaction drops out. For smokers, adding the unrounded coefficients gives $1,466.65 per BMI unit.

HC3 robust standard errors allow for unequal residual variance and adjust for the leverage of individual observations. They change the estimated uncertainty around the fitted coefficients. The smoker slope's variance includes **twice the covariance** between the two coefficients. Its interval uses that combined standard error and a t reference with 1,327 residual degrees of freedom. Adding the endpoints of separate intervals would give the wrong answer.

[Method and calculation code](reports/statistical_validation/methodology_and_limitations.md) · [Archived coefficients and intervals](reports/statistical_validation/statistical_test_results.csv)

</details>

### Regional sensitivity analysis

The Southeast had the highest sample mean and the Southwest the lowest. Their difference was **$2,388.47**. The four regions accounted for about **0.65%** of the variation in recorded charges in the unadjusted comparison.

| Check | p-value | Interpretation |
|---|---:|---|
| Original one-way analysis of variance (ANOVA) | 0.0328 | The test assuming equal within-region variances met the 5% threshold. |
| Brown–Forsythe variance check | 0.0009 | The spread of charges differed across regions. |
| Welch ANOVA | 0.0535 | Allowing for unequal variances moved the result just above the threshold. |

None of the six regional pairs met the 5% threshold after Holm adjustment for multiple comparisons. The sample differences are worth describing, but the evidence for a wider regional difference is inconclusive. This does not establish that the regions are equal.

[Full statistical review](reports/statistical_validation/statistical_validation_report.md) · [Descriptive results](reports/statistical_validation/verified_statistics.csv) · [Tests and intervals](reports/statistical_validation/statistical_test_results.csv)

## Predictive modelling

The original Random Forest averaged predictions from 400 decision trees. A shuffled 80/20 split with seed 42 allocated 1,069 rows to training and 268 to testing. Age, BMI and children entered as numbers. One-hot encoding converted sex, smoking status and region into indicator columns. The comparison fitted preprocessing only on the training portion of each split.

### Results on the same 268 test records

| Model | Test R² | MAE (USD) | RMSE (USD) | Errors over $10,000 |
|---|---:|---:|---:|---:|
| Training mean | −0.0084 | 9,861.80 | 13,612.43 | 91 |
| Linear regression | 0.8069 | 4,177.05 | 5,956.34 | 16 |
| **Random Forest (original)** | **0.8843** | **2,549.17** | **4,610.65** | **19** |
| Gradient Boosting | 0.9001 | 2,542.19 | 4,283.93 | 17 |

- **Mean absolute error (MAE)** is the average size of a miss in dollars. The forest reduced it by about $1,628 per test record compared with linear regression.
- **Root mean squared error (RMSE)** gives greater weight to large mistakes. Boosting had the lowest RMSE, while linear regression had the fewest misses over $10,000.
- **R²** compares squared prediction errors with using the test sample mean. The forest captured about 88.4% of the variation on this split. That percentage does not count correct predictions.

### How stable were the predictions?

The forest's mean R² across five unshuffled folds of the full sample was **0.8386**. In each fold, the model predicted records excluded from that fit. The single test split gave a more favourable result. Across the five folds, average absolute error was about $2,773 for non-smokers and $2,211 for smokers. These differences warrant investigation before relying on a single overall score.

The forest relied most on smoking status. Randomly shuffling that field among the test records increased MAE by about **$7,872** on average across 20 repeats. This measures the model's reliance on the field. It cannot estimate the effect of changing someone's smoking behaviour.

[Model comparison](reports/machine_learning_validation/model_comparison.csv) · [Cross-validation](reports/machine_learning_validation/cross_validation_results.csv) · [Subgroup results](reports/machine_learning_validation/subgroup_performance.csv) · [Permutation importance](reports/machine_learning_validation/feature_importance.csv)

## Technical Decisions and Analytical Limitations

| Decision | Reason and limitation |
|---|---|
| Keep the original forest for the demonstration | Boosting improved test MAE by about $7. A paired bootstrap resampled the same test cases 5,000 times. The 95% interval for that improvement ranged from −$191 to $219, so either model could have the smaller average error. Boosting merits further testing where large errors matter most. |
| Separate exploration from formal evaluation | Filters update the exploratory charts, figures and download. The tests retain their original sample and the model scores retain their original evaluation splits. This prevents a filtered view from silently changing the question. |
| Report associations and uncertainty | The data are observational. Coverage, medical history and other potential differences are unknown. Programme returns, individual savings and causal effects have not been established. |
| Limit individual predictions to examples | The largest observed forest error was $19,998.83. A historical maximum does not bound future errors. The project has no individual prediction intervals or evidence supporting real-world pricing. |
| Treat validation as internal | Two test profiles had identical input values to training profiles but different charges. Without person IDs, independence is uncertain. The test sample was previously examined. Cross-validation reuses the same source. |

**Further work** would first define which errors matter most, test on independent records from the intended population and investigate subgroup errors and fairness. These are proposed checks. The project has no external or time-based validation. [Model limitations](reports/machine_learning_validation/model_limitations.md)

## Installation & Setup

Use **64-bit Python 3.12**. The suite passed on Windows x64 with Python 3.12.8 and in a Linux container with Python 3.12.16. Start in the project root. If you already have the complete workspace open, skip the clone step.

```sh
git clone https://github.com/sergionzeutcho-rgb/Healthcare_insurance.git
cd Healthcare_insurance
```

Check that the copy includes `src/v2/`, `tests/`, the dashboard helpers and the report CSVs listed in the [verification record](reports/reproducibility/verification.md). The original revision alone lacks these additions. Use an unused environment name to keep existing packages intact.

### Windows PowerShell

```powershell
py -3.12 -m venv .venv-check
.\.venv-check\Scripts\python.exe -m pip install -r requirements.txt -c reports/reproducibility/windows-py312-constraints.txt
.\.venv-check\Scripts\python.exe -m pip check
.\.venv-check\Scripts\python.exe -m streamlit run app/healthcare_app.py
```

### macOS or Linux

These commands use the direct [requirements](requirements.txt). The [Windows package snapshot](reports/reproducibility/windows-py312-constraints.txt) is specific to the tested platform.

```sh
python3.12 -m venv .venv-check
source .venv-check/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -m streamlit run app/healthcare_app.py
```

Open the local URL printed by Streamlit, normally `http://localhost:8501`. Stop the server with Ctrl+C. The app prepares v2 in memory and checks the original model's fingerprint before loading it. No training or manual export is needed. Use only the trusted project model.

## Reproduce the results

The [GitHub Actions workflow](.github/workflows/tests.yml) is configured for pushes to `main`, pull requests and manual runs. It installs `requirements.txt` on Ubuntu with Python 3.12, runs `pip check` and executes the complete suite. The job summary reports the outcome and the test step logs individual results. The Windows constraints file is specific to Windows.

Run these checks from the project root with the environment's interpreter. In PowerShell, replace `python` below with `.\.venv-check\Scripts\python.exe`.

```sh
python -B -X utf8 -m unittest discover -s tests -v
python -B src/v2/etl.py
python -B src/v2/validate_models.py --check
```

| Check | Expected outcome for this revision |
|---|---|
| Automated tests | 36 pass across ETL, statistics, model training, prediction and dashboard behaviour. |
| ETL | The cleaned data and saved audit agree. The default run writes no files. |
| Model comparison | The script refits the comparison models and checks 13 summary, 40 fold, 88 subgroup and 12 importance rows. |

For the complete statistical replay, follow the [calculation appendix](reports/statistical_validation/methodology_and_limitations.md). It checks 752 descriptive and diagnostic rows and 73 statistical test rows. The routine suite checks the main findings independently.

For a separate cleaned CSV, run `python -B src/v2/etl.py --output-dir data/v2/processed` with a destination that does not yet exist. To inspect the historical work, open the [saved notebook](jupyter_notebooks/Healthcare_insurance.ipynb) in a notebook viewer. **Running the original v1 scripts or notebook save cell can overwrite historical files.** Use the verification commands above to preserve them.

[Verification record](reports/reproducibility/verification.md) · [Dashboard testing](reports/dashboard/dashboard_testing_report.md)
