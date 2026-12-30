# Final repository audit

**30 December 2026 · Healthcare Insurance Analytics · Baseline `42baef6da23f9448860228a6b94f298ff3260ee4`**

**Result.** All 34 unchanged tests passed on Windows and in a fresh Linux container. The public dashboard passed a five-page browser check. The new GitHub Actions workflow passed local validation. A hosted Actions result is still outstanding.

The audit covered the current checkout and the public service linked in the README. Local HEAD, the GitHub API and the remote main branch agreed on the baseline revision. The original analysis is preserved at `0076e41`. The intervening release included the AI-assisted validation, comparison models, revised ETL, dashboard and reproducibility work. This audit made local documentation and CI changes only.

## Findings and changes

| Priority | Evidence before the edit | Change |
|---|---|---|
| Automated testing | GitHub listed zero workflows. Git reported that the existing `.github/` rule would ignore the proposed workflow. | Removed that rule from [the ignore file](../../.gitignore) and added [Python tests](../../.github/workflows/tests.yml). Checks for local secrets, environments and generated outputs remain in place. |
| Project history | The README described the five-page app as local. The earlier dashboard and reproducibility reports accurately recorded their own testing stages. | Updated the [README](../../README.md) to distinguish the original capstone, follow-up analyses and later release. Added a dated deployment check and a short skills section linked to evidence. Preserved earlier reports. |
| Regression | The README showed the two slopes without the interaction coefficient or how their uncertainty was calculated. | Added the reference group, centring, interaction, robust standard errors and confidence intervals. No validated estimate changed. |
| Security and maintenance | The model loaders check the expected digest. Two saved notebook outputs contain machine-specific user-directory paths. | Retained the original files and recorded the exposure without reproducing private details. No credential or model replacement was needed for the audit. |

## Files examined

The baseline contained 60 tracked files. The review combined a tracked-text pattern scan, source and configuration inspection, checks of results against CSVs, and integrity comparisons. Binary files were excluded from the text scan.

SHA-256 comparisons before and after the review confirmed that 58 baseline files were byte-for-byte unchanged, including the raw and processed data, notebook, saved forest, application, tests and all previous reports. Only the README and ignore rules changed among the original 60 files. The workflow and this report are new. The README and audit links were checked for local path casing and valid section anchors, and all three embedded screenshots were readable.

| Area | Files and evidence |
|---|---|
| Build and deployment | [Requirements](../../requirements.txt), [Windows constraints](../reproducibility/windows-py312-constraints.txt), [Python version](../../.python-version), [Procfile](../../Procfile), [startup script](../../setup.sh), [slug exclusions](../../.slugignore), [Streamlit theme](../../.streamlit/config.toml), `.gitignore` and the new workflow |
| Historical evidence | [Original notebook](../../jupyter_notebooks/Healthcare_insurance.ipynb), [v1 scripts](../../src/v1/), [raw and processed snapshots](../../data/v1/) and the [original model](../../models/v1/insurance_model.joblib) |
| Current implementation | [ETL](../../src/v2/etl.py), [model validation](../../src/v2/validate_models.py), [dashboard](../../app/healthcare_app.py), [calculations and model loading](../../app/analysis.py), [charts](../../app/charts.py) and [styles](../../app/dashboard.css) |
| Verification | [Existing tests](../../tests/), [statistical results](../statistical_validation/), [model results](../machine_learning_validation/), [quality checks](../data_quality/), [dashboard evidence](../dashboard/) and [reproduction instructions](../reproducibility/verification.md) |

## Automation and test results

The workflow runs on pushes to `main`, pull requests and manual dispatch. It uses an Ubuntu runner, Python 3.12 and the cross-platform `requirements.txt`. The Windows version snapshot stays separate. The job grants read-only repository contents access, disables credential persistence and pins the checkout and Python setup actions to verified commit IDs. It runs `pip check` before test discovery.

Verbose output goes to the step log. Bash pipeline failure propagation prevents the log capture command from masking a failed test. The summary step runs even if a previous step fails. It reports the test outcome and available counts, or explains that a test log was unavailable.

| Check | Observed outcome |
|---|---|
| Isolated Windows environment, Python 3.12.8 | `pip check` passed. All 34 tests passed. |
| Disposable Linux container, Python 3.12.16 | Installed cross-platform requirements against a read-only project copy. `pip check` passed. All 34 tests passed. |
| Workflow syntax and action inputs | actionlint 1.7.12 returned exit code 0. The action metadata at the pinned revisions included the configured inputs. |
| Linux replay of the workflow shell steps | Installation, dependency check, test command and job summary ran in Bash. The summary reported 34 tests and OK. |
| Failure reporting | A separate synthetic test in a temporary directory failed deliberately. The test step returned a non-zero status and the summary reported one failure. The project suite was unchanged. |
| Hosted GitHub Actions | No hosted run of the new workflow was performed. The local container is a Linux check, not a GitHub-hosted Ubuntu runner. |

The complete suite includes 13 ETL tests, five statistical tests, eight model checks and eight dashboard checks. The existing tests fit separate estimators in memory and use the original saved forest only for prediction. No original training script or notebook cell was run. Neither the saved model nor the analytical tests were edited.

### Repeat the checks

Use the [installation instructions](../../README.md#installation--setup) and the selected environment's Python from the repository root.

```sh
python -m pip check
python -B -X utf8 -m unittest discover -s tests -v
```

The default ETL verification is `python -B src/v2/etl.py`. The separate model comparison command described in the README fits new estimators. It is unnecessary for the routine CI job.

## BMI and smoking interaction

An independent in-memory check used the raw CSV after removing the exact repeated row. Ordinary least squares included age, children, recorded sex, region, BMI centred at 30, a smoker indicator and their BMI–smoking interaction. HC3 robust uncertainty used a t reference with 1,327 residual degrees of freedom. Estimates, standard errors and confidence limits agreed with the [archived rows](../statistical_validation/statistical_test_results.csv) at relative tolerance 1 × 10⁻⁸ and zero absolute tolerance.

| Quantity | Estimate (USD) | HC3 standard error | 95% confidence interval (USD) |
|---|---:|---:|---:|
| Non-smoker BMI slope, per unit | 23.58 | 22.59 | −20.74 to 67.89 |
| Additional slope for smokers, per unit | 1,443.07 | 63.29 | 1,318.91 to 1,567.23 |
| Smoker BMI slope, per unit | 1,466.65 | 60.78 | 1,347.42 to 1,585.87 |
| Smoker versus non-smoker contrast at BMI 30 | 22,876.51 | 377.83 | 22,135.30 to 23,617.72 |

**Technical interpretation.** The main BMI coefficient is the slope at smoker indicator zero. The interaction is the additional slope at indicator one. The original additive model's common slope of $339.25 belongs to a different specification. For the smoker slope, the variance of the coefficient sum includes twice their covariance. The check used the full HC3 covariance matrix. HC3 adjusts uncertainty for unequal error variance and leverage. It does not resolve omitted variables or dependence.

**In simple terms.** Higher BMI went with much higher recorded charges among smokers. For non-smokers the interval includes zero. These data compare different records and do not follow individual changes in BMI or smoking. They cannot show how much someone would save by losing weight or quitting.

## Deployment status

**Verified on 30 December 2026.** The [public Heroku dashboard](https://healthcare-insurance-analysis-458367d6f53e.herokuapp.com/) returned HTTP 200. Headless Chromium exercised the public application and checked the following results.

| Page | Observed |
|---|---|
| Executive overview | Validated dataset label and 1,337 records |
| Data exploration | Selecting smokers produced the 274-record download control |
| Statistical insights | Regional p-values of 0.0328 and 0.0535 |
| Predictive modelling | Test R² of 0.8843 and both diagnostic plots |
| Individual prediction | The fictional default profile produced the rounded $5,173 estimate and the insurance quote disclaimer |

The check used public controls only. It did not download individual data, inspect hosting credentials or redeploy. This is a point-in-time observation. The historical [dashboard testing report](../dashboard/dashboard_testing_report.md) describes earlier local checks.

The [Kaggle listing](https://www.kaggle.com/datasets/willianoliveiragibin/healthcare-insurance) returned HTTP 200. This confirms link availability only. It does not independently authenticate the bundled CSV or establish its sampling method. The README clone URL resolved to the expected GitHub main branch. The localhost address is a local launch example.

## Security and maintainability

- **Secrets and paths.** Searches of tracked text for common credentials, embedded URL credentials, email addresses and local user paths found no matching credential strings. Two historical notebook outputs contain local path information. The scan found no corresponding user-directory dependency in executable project code. The notebook was left unchanged. The review did not scan every historical Git object, third-party service, binary payload or ignored local file.
- **Model integrity.** Both current loaders check the expected SHA-256 on the same bytes subsequently passed to joblib. An existing test confirms rejection before loading an unknown file. A digest in the same repository cannot protect against an attacker replacing both the model and expected digest. Use trusted revisions and reviewed model files.
- **Error handling.** ETL rejects malformed values, protects existing export directories and reports validation failures. The dashboard reports a general verification error for specified input and dependency failures. This avoids exposing raw exceptions in those cases but makes diagnosis harder. The dashboard trusts the archived report CSVs and caches by file modification time.
- **Dependencies.** The direct pins correspond to code, notebook or test imports, plus PyArrow for Streamlit tables. The earlier clean-install failure documents why the PyArrow pin matters. No removal was justified. Passing `pip check` establishes declared dependency compatibility, not freedom from vulnerabilities.
- **Deployment configuration.** The legacy startup script requests `enableCORS = false`. Streamlit's installed configuration code warns about combining this with XSRF protection. Effective production settings were not inspected. Neither startup configuration nor application code changed.

## Remaining limitations and recommendations

1. After the workflow is published, check its first hosted run and job summary. Confirm the permissions and runtime on the actual runner before requiring the check for merges.
2. Review the historical notebook path exposure with the owner before any separate sanitisation or history change. Use a cleared presentation copy for future public sharing. A new copy alone does not remove earlier public history.
3. Check the effective Heroku CORS and XSRF settings in a controlled environment before making any deployment change. Consider redacted server-side diagnostics for verification failures.
4. Review indirect dependencies and action revisions periodically in isolation. Retain the analytical comparisons and model integrity checks during upgrades.
5. Treat these results as internal validation. The checks cannot establish representativeness, fairness, causal effects or predictive accuracy on a new population.
