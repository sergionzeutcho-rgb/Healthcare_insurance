# Does the original Random Forest improve charge estimates?

**Phase 3 · Healthcare Insurance · 30 December 2026 · Original repository commit `0076e41`**

**Yes, against both simple benchmarks.** On the same 268 test records, the forest reduced mean absolute error by **$1,627.88 (39.0%)** relative to Linear Regression and **$7,312.63 (74.2%)** relative to predicting the training mean. It beat both on average error in every fold of both validation exercises.

**Recommendation.** Retain the Random Forest as the original project model. If reducing large errors is the main goal, take Gradient Boosting forward for independent evaluation. It had lower root mean squared error on the holdout and in all ten fold comparisons. Its holdout advantage on mean absolute error was only $6.98, and the forest had the lower median absolute error. Neither model is ready for pricing.

[Comparison](model_comparison.csv) · [Individual folds](cross_validation_results.csv) · [Subgroups](subgroup_performance.csv) · [Feature importance](feature_importance.csv) · [Limitations](model_limitations.md) · [Reproduction code](../../src/v2/validate_models.py)

## 1. What was reproduced

The [original notebook](../../jupyter_notebooks/Healthcare_insurance.ipynb) trained the model in cell 61, saved it in cell 63 and ran five-fold validation in cell 71, using zero-based cell numbers. The [v1 training script](../../src/v1/train.py) implements the same holdout recipe. Its preprocessing step is named `preprocessor`. The notebook and the committed binary use `preprocess`. Only the notebook runs cross-validation. Neither original training route was executed during this review.

| Measure | Historical reference | Saved v1 evaluated now | Independent reconstruction |
|---|---:|---:|---:|
| Test R² | 0.8843 | 0.8843 | 0.8843 |
| Mean absolute error (MAE) | $2,549.17 | $2,549.17 | $2,549.17 |
| Root mean squared error (RMSE) | $4,610.65 | $4,610.65 | $4,610.65 |
| Largest absolute error | $19,998.83 | $19,998.83 | $19,998.83 |
| Mean five-fold R² | 0.8386 | Requires five fresh fits | 0.8386 |

The largest error was documented in [Phase 2](../statistical_validation/statistical_validation_report.md), rather than printed in the original notebook. The other references are original notebook results. **All five match at the reported precision.** The saved and refitted pipelines agreed on each test prediction to within $0.0000001. The tiny difference in summation order is consistent with running the refit on one worker instead of all available workers.

| Audit question | Technical explanation | Plain English |
|---|---|---|
| What was predicted? | The target is continuous `charges`. Predictors are age, sex, BMI, children, smoking status and region. The 1,337-row processed snapshot preserves v1 order. | The model estimates a recorded charge from six characteristics. The file does not establish an annual premium. |
| Which records were used? | The shuffled 80/20 split used seed 42, yielding 1,069 training and 268 test rows. No stratification. | All models learned from the same records and faced the same test. The seed lets another analyst recreate the split. |
| How were inputs prepared? | A training-fitted column transformer passed age, BMI and children through unchanged. One-hot encoding expanded sex, smoker and region to eight indicators, for 11 forest inputs. Unknown levels map to zeros in that block. | Category labels became yes/no columns. New categories can be processed, but their reliability is unknown. |
| How was the forest fitted? | 400 bootstrap trees, seed 42, squared-error splits, all features eligible at each split, no depth cap, minimum leaf size one. | The model averaged 400 trees trained on different samples drawn with replacement. Small leaves can follow unusual records closely. The original tree count was preserved without claiming it was optimal. |
| Was there leakage? | No target or derived charge field entered the features. Encoders were refitted inside each training split. Two holdout rows shared all six features with training rows but had different charges. | No direct route for the answer to enter the inputs was identified. Matching profiles do not establish that two records refer to the same person. No unique ID is available. |
| What remains uncertain? | The holdout was previously inspected. Historical full-data cross-validation also uses those rows. There is no external or time-based test here. | Repeating the same test establishes reproducibility. It cannot tell us how well the model would work in a different population. |

## 2. New comparison on the original test rows

| Method | R² | MAE | RMSE | Median absolute error | Errors over $10,000 |
|---|---:|---:|---:|---:|---:|
| Training mean | −0.0084 | $9,861.80 | $13,612.43 | $7,657.79 | 91 |
| Linear Regression | 0.8069 | $4,177.05 | $5,956.34 | $2,666.19 | 16 |
| Random Forest | 0.8843 | $2,549.17 | $4,610.65 | **$1,081.00** | 19 |
| Gradient Boosting | **0.9001** | **$2,542.19** | **$4,283.93** | $1,523.11 | 17 |

| Decision | Technical explanation | Plain English |
|---|---|---|
| Mean baseline | DummyRegressor uses the training mean of $13,030.20. This minimises squared training error among constants. The test mean was $14,272.01. | Everyone receives the same estimate. The slightly negative R² arises because the two averages differ. |
| Linear baseline | Ordinary least squares with an intercept, three numeric inputs and one reference category omitted per categorical field. No interactions. | It gives a straightforward benchmark where each input contributes a fixed amount. The omitted categories avoid repeating the same information. |
| Original forest | Same algorithm and inputs as v1. Its MAE and RMSE were 39.0% and 22.6% lower than Linear Regression. | The forest made substantially smaller mistakes on average. It still exceeded $10,000 more often than the linear model on this split. |
| Additional comparison | Gradient Boosting used 100 sequential depth-three trees, learning rate 0.1, squared loss and seed 42. Phase 2 found different BMI slopes by smoking group, supporting one further interaction-capable model. No tuning. | Each new small tree tries to correct errors made by earlier trees. It offers a different way to learn combinations of characteristics. |
| Metric choice | MAE measures mean absolute distance. RMSE takes the square root of mean squared distance. R² equals one minus squared error divided by squared deviations from the evaluation mean. | MAE gives the average miss in dollars. RMSE gives extra weight to big misses. R² measures how well the model captures differences between records. It is not a percentage of people predicted correctly. |

### How stable was the gain?

The paired bootstrap resampled the 268 test rows together across models 5,000 times with seed 42. Each gain equals reference MAE minus candidate MAE. The limits are the 2.5th and 97.5th percentiles, conditional on the fitted models, this test sample and independent rows. They omit retraining, selection and population uncertainty.

| Candidate compared with reference | MAE reduction | Approximate 95% paired interval | Plain English |
|---|---:|---:|---|
| Forest vs training mean | $7,312.63 | $6,251.54 to $8,435.53 | A substantial advantage over giving everyone the same estimate. |
| Forest vs linear | $1,627.88 | $1,179.67 to $2,077.24 | The average advantage persisted across resampled groups of cases. |
| Boosting vs forest | $6.98 | −$190.81 to $219.16 | Either model could have the lower average error under resampling. This is not an equivalence test. |

**Overlap check.** Excluding the two matching profiles from scoring alone left 266 rows. MAE was $9,891.10 for the mean, $4,170.23 for linear, $2,477.32 for the forest and $2,488.06 for boosting. The forest still beat the simple methods. The small MAE lead between the tree models reversed. No record was removed from the primary evaluation.

## 3. Two five-fold checks

The original check uses five unshuffled folds of all 1,337 rows. The additional check shuffles only the 1,069 original training rows with seed 42, leaving the prior holdout out of every fit and score in that check. Neither scheme was used for hyperparameter search. Each model uses identical fold membership within a scheme.

| Model | Full mean R² (fold SD) | Full mean MAE | Full mean RMSE | Training-only mean R² | Training-only mean MAE | Training-only mean RMSE |
|---|---:|---:|---:|---:|---:|---:|
| Training mean | −0.0007 (0.0005) | $9,094.48 | $12,101.89 | −0.0025 | $8,789.32 | $11,688.80 |
| Linear | 0.7467 (0.0247) | $4,199.80 | $6,074.29 | 0.7228 | $4,221.96 | $6,123.65 |
| Forest | 0.8386 (0.0333) | $2,657.59 | $4,824.61 | 0.8221 | $2,718.09 | $4,879.29 |
| Boosting | 0.8545 (0.0310) | $2,503.07 | $4,578.61 | 0.8343 | $2,652.90 | $4,714.58 |

**Technical explanation.** Forest R² ranged from 0.7776 to 0.8729 across the original folds. Its mean falls below the README target of 0.85 despite the higher single test score. Boosting had lower MAE than the forest in five of five original folds and three of five training-only folds. Its RMSE was lower in every fold of both schemes. Overlap between training sets means the folds are dependent. Fold SD uses divisor five and does not provide a confidence interval.

**Plain English.** The original test happened to give a more favourable result than the average across several splits. Both tree methods improved on the simpler benchmarks. Boosting showed the clearest advantage when a large error carried more weight. Reusing the records means these are internal checks, not ten independent trials.

## 4. Where errors occurred

**Technical explanation.** Residuals equal actual minus predicted charges. For the forest, the test mean was −$228.34, median −$733.27 and skewness 2.23. The 90th and 95th percentiles of absolute error were $6,098.76 and $14,261.20. The three largest errors contributed 17.85% of total squared error. Boosting had mean residual −$265.95, median −$1,220.34, skewness 2.81 and 95th percentile absolute error $12,777.74. The linear method produced one negative holdout prediction. Predictions were not clipped.

**Plain English.** The forest often estimated too much, while some cases cost much more than predicted. These errors can cancel out in a simple average. Half the forest's absolute errors were about $1,081 or less, yet 19 of 268 exceeded $10,000. The worst observed error is no ceiling on future mistakes.

**Sensitivity to high training charges.** A separate diagnostic capped 11 training charges at the training 99th percentile ($48,006.54). All test outcomes stayed untouched. Forest MAE moved from $2,549.17 to $2,520.36 and RMSE from $4,610.65 to $4,589.81. Boosting MAE moved from $2,542.19 to $2,466.61. These modest changes show that high values influenced the fits. They provide no justification for deleting large genuine claims or adopting the cap based on this test.

## 5. Subgroups

For better coverage, the primary subgroup table pools the five original folds. Each row receives a prediction from a pipeline fitted without that row. Error measures are recalculated inside each group. The [full table](subgroup_performance.csv) includes both the original holdout and these out-of-fold predictions for all four candidates.

| Group | n | Forest R² | Forest MAE | Forest RMSE | Boosting MAE |
|---|---:|---:|---:|---:|---:|
| Non-smoker | 1,063 | 0.309 | $2,773 | $4,981 | $2,585 |
| Smoker | 274 | 0.865 | $2,211 | $4,237 | $2,187 |
| Age 18–25 | 305 | 0.809 | $2,779 | $5,132 | $2,701 |
| Age 26–35 | 268 | 0.829 | $2,684 | $4,681 | $2,603 |
| Age 36–45 | 264 | 0.862 | $2,171 | $4,478 | $2,042 |
| Age 46–55 | 284 | 0.777 | $3,228 | $5,359 | $2,791 |
| Age 56–65 | 216 | 0.861 | $2,299 | $4,269 | $2,286 |
| BMI below 18.5 | 20 | 0.654 | $2,640 | $4,433 | $2,057 |
| BMI 18.5 to below 25 | 225 | 0.581 | $2,680 | $4,845 | $2,301 |
| BMI 25 to below 30 | 386 | 0.658 | $2,474 | $4,693 | $2,403 |
| BMI 30 or above | 706 | 0.885 | $2,752 | $4,924 | $2,635 |

| Finding | Technical explanation | Plain English |
|---|---|---|
| Smoking | Group R² uses each group's own mean and variation. On the single test, smoker and non-smoker MAE were $2,542 and $2,551. Their mean signed errors were +$785 and −$521. | Similar average misses can hide a tendency to underestimate one group and overestimate another. The much lower non-smoker R² also reflects a narrower range of charges. |
| Age | Forest out-of-fold MAE was highest at 46–55 and lowest at 36–45. The highest holdout MAE occurred at 26–35. The oldest observed age was 64. | The ranking depends partly on which records were tested. Use these differences as leads for investigation. |
| BMI | The reporting bands implement the documented lower-inclusive cut points in memory. Five boundary records therefore differ from v1 labels. Continuous BMI alone entered the model. Only six holdout and 20 total records had BMI below 18.5. | This corrects the reporting groups without changing the source data or predictions. A handful of cases cannot support a strong comparison. |

These are descriptive checks across overlapping groups. They do not establish fairness or population differences.

## 6. What the tree models relied on

Each input was randomly reordered across the 268 test records 20 times before encoding. Values are the mean **increase in MAE in USD**. The CSV includes the spread across shuffles.

| Input | Forest | Boosting |
|---|---:|---:|
| Smoking status | $7,872 | $7,867 |
| Age | $2,825 | $2,687 |
| BMI | $2,014 | $1,907 |
| Children | $376 | $237 |
| Region | $181 | $53 |
| Sex | −$17 | $14 |

**Technical explanation.** This measures reliance on information in the test set under an MAE scoring rule. The original notebook measured training split impurity reduction. The two rankings can differ, particularly for age and BMI. Shuffling an original feature keeps its encoded indicators together but can break associations with other inputs. The small negative forest value for sex is within its $22 shuffle SD. It does not establish a protective effect or the value of removing that field.

**Plain English.** Mixing up smoking status damaged estimates most, followed by age and BMI. The $7,872 figure measures how much prediction error increased. It does not measure the cost of smoking or the saving from quitting.

### BMI profiles by smoking status

For each smoking group, the pipeline sets BMI to each displayed value in turn, keeps the other recorded inputs and averages the resulting predictions. These are subgroup partial-dependence summaries, printed by the script in USD.

| Model and holdout group | BMI 25 | BMI 29 | BMI 30 | BMI 31 | BMI 35 |
|---|---:|---:|---:|---:|---:|
| Forest, non-smokers (208) | 9,417 | 8,266 | 9,021 | 8,881 | 8,711 |
| Forest, smokers (60) | 21,546 | 23,561 | 28,030 | 40,051 | 40,960 |
| Boosting, non-smokers (208) | 8,920 | 8,275 | 8,665 | 8,645 | 8,826 |
| Boosting, smokers (60) | 21,642 | 23,522 | 24,297 | 39,897 | 40,307 |

**Technical explanation.** Both fitted models show an abrupt transition around BMI 30–31 among smoker profiles. The estimates at 30 differ considerably. Tree splits can create steps and a fixed BMI may produce unusual combinations with other variables. No biological threshold was estimated. Global permutation and these profiles address the question directly, so no individual SHAP attribution or additional dependency was introduced.

**Plain English.** A small change to the BMI input sometimes produces a very large change in the estimate. This is a warning about using model output for an individual decision. It cannot tell us what would happen if a person changed their weight.

## 7. Reproduction and evidence guide

Use the original project root. The validation run used Python 3.12.8, scikit-learn 1.3.1, pandas 2.1.1, NumPy 1.26.1, SciPy 1.13.1 and joblib 1.5.3. The latter two differ from the main requirements pins. An isolated environment matching this run can use the following commands.

```shell
python -m pip install numpy==1.26.1 pandas==2.1.1 scipy==1.13.1 joblib==1.5.3 scikit-learn==1.3.1
python -B src/v2/validate_models.py --check
python -B -m unittest discover -s tests -v
```

To save another set of CSVs, use `python -B src/v2/validate_models.py --output-dir reports/ml_replay` with a new or empty directory. The code checks the SHA-256 fingerprints of the processed data and trusted model before loading. Never load an unknown joblib file. The command writes no models. The original dashboard, training code, notebook and deployment are unchanged.

- **Comparison file.** `saved_v1` comes directly from the binary. `random_forest` is the fresh reconstruction. The two `_oof` rows per model pool predictions. `fold_mean_*` and `fold_sd_*` summarise the five scores separately. Pooled R² uses one overall denominator. Mean fold R² averages five ratios, explaining 0.8403 versus 0.8386 for the forest.
- **Fold file.** `v1_full` reproduces historical split order. `training_only` is the new shuffled check. `shared_profiles` counts validation rows with identical six-field training profiles in that fold.
- **Subgroup file.** Counts below 30 are flagged for caution, a reporting convention rather than a reliability guarantee. The same cases appear in each grouping dimension. Do not add counts across dimensions.
- **Importance file.** Positive values indicate worse predictions after shuffling. SD reflects shuffle variability alone. Blank comparison cells mean a diagnostic was not applicable to that row. All charge and error amounts use the project's USD convention.
