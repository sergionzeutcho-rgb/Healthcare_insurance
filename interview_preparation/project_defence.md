# Defending the project in an HEO interview

## What I personally did

> I completed the original healthcare insurance capstone, from extracting and cleaning the data through statistical analysis, training the Random Forest and building and deploying the Streamlit dashboard. I used AI tools for development assistance. I was responsible for the analytical direction, the decisions I made and the original implementation.
>
> During interview preparation, I asked for an additional AI-assisted review. That review independently reproduced my results, introduced comparison models and checked how errors varied across groups. I keep those later findings separate from what I originally delivered.

Use the first person for actions you actually performed. If asked about a follow-up calculation you have not personally run, describe what the validation code did and show the evidence. The five-page version is local. The original hosted dashboard was left unchanged during the review.

## Where my contribution begins and ends

| Work | What I can say | Evidence to show |
|---|---|---|
| Original project | “I took responsibility for the project from the source CSV to deployment. I used GitHub Copilot to assist with development.” | [Original notebook](../jupyter_notebooks/Healthcare_insurance.ipynb) and [original ETL](../src/v1/etl.py) |
| Later review | “I requested a further AI-assisted review. It reproduced the original analysis, tested assumptions, compared models, strengthened validation and revised the local dashboard.” | [Regional sensitivity analysis](../reports/statistical_validation/statistical_validation_report.md), [comparison pipeline](../src/v2/validate_models.py) and [local dashboard](../reports/dashboard/dashboard_design_decisions.md) |
| Outside the evidence | “I have no external evaluation, measured savings or evidence that anyone used these estimates to make operational decisions.” | [Model limitations](../reports/machine_learning_validation/model_limitations.md) |

**If asked how you checked AI-assisted work**, give a calculation you understand. “The linear model’s average miss was $4,177.05 and the forest’s was $2,549.17. The difference is $1,627.88. Dividing that by the linear model’s error gives 39%. That is a reduction in prediction error.” Distinguish any checks you have run yourself from the subsequent automated verification.

## Evidence to have open

| Evidence | What it establishes | Plain English explanation |
|---|---|---|
| [Original notebook](../jupyter_notebooks/Healthcare_insurance.ipynb) and [training script](../src/v1/train.py) | The notebook records the original holdout, figures, feature importances and five-fold scores. The script provides a separate holdout training route. | These are the original analytical decisions and outputs. Use the saved notebook for reference. Running its save cell or the v1 training script can overwrite the model. |
| [Statistical validation](../reports/statistical_validation/statistical_validation_report.md) | Reproduces the original tests and separates sensitivity checks from historical results. | It shows where the evidence held up and where a more cautious conclusion was needed. |
| [Phase 3 code](../src/v2/validate_models.py) and [tests](../tests/test_validate_models.py) | A separate pipeline verifies the original binary and repeats the comparison using training-fitted encoders. | Another analyst can rerun the check without changing the original project. |
| [Model comparison](../reports/machine_learning_validation/model_comparison.csv) and [subgroup results](../reports/machine_learning_validation/subgroup_performance.csv) | The saved and fresh forecasts agree. Performance varies by evaluation design, group and error measure. | The model has measurable value over simpler methods, with real limits for individual cases. |
| [Data quality audit](../reports/data_quality/data_validation_results.csv) and [verification record](../reports/reproducibility/verification.md) | One repeated row removed. Five BMI band labels corrected. All 34 automated tests passed in the isolated Windows check. | The revised categories leave the charges and six model inputs unchanged. |

## Three decisions worth defending

### 1. Comparing with a simple alternative

**Technical explanation.** The later evaluation compared fitted pipelines on identical records. The forest reduced holdout MAE by 39.0% against additive Linear Regression. The approximate paired interval for the dollar reduction was $1,179.67 to $2,077.24.

**Plain English.** “I can explain what the extra complexity achieved. On the same records, the forest's estimate was about $1,628 closer on average. That is an improvement in prediction. I have no evidence of a financial saving to an organisation.”

### 2. Correcting an overstatement

**Technical explanation.** The historical dashboard used “accuracy” for R². The reviewed local version separates explained variation, average error and large individual misses. The reconstructed holdout gave R² 0.8843, RMSE $4,610.65 and maximum absolute error $19,998.83.

**Plain English.** “My earlier wording could give someone the impression that 88% of predictions were correct. The model captured about 88% of the variation in test charges. Its largest observed mistake was almost $20,000. I’d show that alongside the average error so a decision-maker understands the risk.”

### 3. Recommending a model proportionately

**Technical explanation.** Gradient Boosting had lower RMSE across both five-fold checks. The holdout MAE difference was small and sensitive to two matching profiles. The forest had a smaller median absolute error. All results are internal.

**Plain English.** “I would retain the original forest for the demonstration. If the priority were reducing very large errors, I would test boosting on fresh data next. The choice depends on the consequences of being wrong.”

## If challenged on analytical integrity

**“What did the review catch that a chart alone could miss?”** Five records had BMI values exactly on category boundaries. The historical code placed them in the lower band. The revised ETL checks the intended boundaries, compares the other nine columns in order and confirms that the forest still receives the original BMI numbers. A corrected label can change a subgroup count without changing a prediction.

**“Why bother testing a working dashboard?”** A separate environment passed its package checks but failed two dashboard tests. The problem was a table dependency incompatible with the reviewed numerical environment. Pinning the compatible version restored both views. This is an example from the later review. The [test record](../reports/reproducibility/verification.md) documents the checks and their limits.

**“Why did the regional conclusion change?”** The original ordinary ANOVA reproduced at p = 0.0328. Unequal spread made Welch ANOVA a useful sensitivity check, giving p = 0.0535. In plain English, the evidence for a difference depended on an assumption that did not hold up well. I would describe the regional averages and the uncertainty together.

**“Did you prove the model was unbiased?”** No. On the holdout, signed errors averaged +$785 for smokers and −$521 for non-smokers. That means the estimates were low on average in one group and high in the other. These figures warrant investigation. They do not establish discrimination or fairness.

**“Was the model externally validated?”** No. A test split and cross-validation both reuse the same source. A new time period or representative independent sample would test whether the results carry over.

**“What was the business impact?”** The demonstrated outputs are a working analytical project, visualisations and measurable internal prediction performance. The repository does not document realised savings, policy changes or improvements in customer outcomes.

## Link to public service

> For an Insolvency Service analysis, I would start with the decision the evidence needs to support. I would agree definitions, check data quality, compare against a simple benchmark and show where uncertainty could change the recommendation. If a result affected how cases were prioritised, I would want to understand which groups were most exposed to mistakes and how those decisions could be reviewed.

That is a proposed transfer of analytical practice. This project did not use insolvency records or measure outcomes for the Insolvency Service.

**If asked for a specific example**, consider a hypothetical comparison of completion times. Agree the start and end dates, check whether transfers or reopened cases count twice, and show how many cases remain open. Comparing completed cases alone can leave out the longest-running work. Compare similar case types before drawing conclusions about an office. Explain what extra evidence would change the recommendation.

[Presentation](presentation_outline.md) · [Panel questions](technical_questions.md) · [Plain-English vocabulary](interview_vocabulary.md)
