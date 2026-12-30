# Explaining the insurance model in an HEO interview

[Five-minute talk](presentation_outline.md) · [Evidence and method](../reports/machine_learning_validation/machine_learning_validation_report.md) · [Limitations](../reports/machine_learning_validation/model_limitations.md) · [Practice questions](technical_questions.md)

## A 40-second explanation

> I trained a Random Forest to estimate a recorded charge from six characteristics. On 268 records set aside for testing, it missed by about $2,550 on average. A later comparison found that was 39% lower than the average error from linear regression. I’d also show the panel where the model struggled. Nineteen estimates were over $10,000 out. That’s why I’d use it to explore patterns and avoid offering individual quotes.

## Point to the comparison table

**Original work.** I trained and evaluated the forest. **Later review.** The comparison used the same split to check whether the forest improved on simpler methods and how it compared with boosting. The reviewed local predictor still uses the saved forest.

| Method | Holdout R² | MAE (USD) | RMSE (USD) | Misses over $10,000 |
|---|---:|---:|---:|---:|
| Training mean | −0.0084 | 9,861.80 | 13,612.43 | 91 |
| Linear regression | 0.8069 | 4,177.05 | 5,956.34 | 16 |
| Original Random Forest | 0.8843 | 2,549.17 | 4,610.65 | 19 |
| Gradient Boosting | 0.9001 | 2,542.19 | 4,283.93 | 17 |

**How to read the [diagnostic plots](../reports/dashboard/screenshots/model.png).** In the left chart, predicted charge is vertical. Above the diagonal means the estimate was too high. In the right chart, actual minus predicted is vertical. Above zero means the estimate was too low. A panel member may ask why the signs appear reversed.

**Which model won?** The forest had the lowest median absolute error ($1,081). Boosting had the lowest MAE and RMSE. Linear regression had the fewest misses above $10,000. This threshold is descriptive. Its relevance would need to be agreed before an operational evaluation.

## What the methods mean

| Concept | Technical explanation | Plain English |
|---|---|---|
| Regression | The target is a continuous recorded charge in USD. | We estimate an amount of money. |
| Inputs | Age, recorded sex, BMI, children, smoking status and region. The target is excluded. | The model receives six details and has to estimate the missing charge. |
| Train and test | A seeded random split allocated 1,069 rows to training and 268 to evaluation. | We let the model learn from four fifths of the records and checked it on the rest. |
| Random seed | Seed 42 recreates the random split and tree sampling given the same data order and software. | It allows another analyst to repeat the exercise. The number itself has no special predictive power. |
| Encoding | One-hot encoding expands categories into binary indicators. The linear model drops a reference level for each field. | Each category becomes a yes/no input the model can use. |
| Pipeline | Each training fold fits its own encoder and model together. | The preparation steps learn only from records available for training. |
| Data leakage | Evaluation information entering a fit can make scores optimistic. No target input was found. Two matching training profiles were checked separately. | Giving a model clues from its test would make the exercise unfair. |
| Dummy Regressor | All predictions equal the training mean of $13,030.20. | This tells us what happens if we ignore individual details. |
| Linear Regression | Least squares estimates a shared additive slope for each input. | It uses a fixed contribution for each characteristic. It gives us a simple comparison. |
| Random Forest | An average of 400 regression trees fitted to samples drawn with replacement. Branches can represent interactions. | Many decision trees make estimates and the model averages them. A characteristic can matter differently in different groups. |
| Gradient Boosting | A sequence of 100 shallow trees progressively reduces squared error. | Each new tree tries to improve the mistakes left by earlier trees. This was a later comparison. |
| Five-fold validation | Each fifth is scored using a fresh pipeline fitted on the other four fifths. | Every record gets a turn in the test set. This shows how much results depend on the split. |
| Out-of-fold estimates | Each row has a prediction from a fit that excluded it. Scores can then be recalculated separately for each group. | We can check a larger set of people without letting the model see their answers during their own training run. |

## Four numbers to remember

| Measure | Technical explanation | Plain English |
|---|---|---|
| Test R² **0.8843** | One minus the ratio of squared prediction error to squared deviations around the test mean. It can be negative. | The model captured about 88% of the variation in test charges. This does not mean 88% of individual estimates were correct. |
| MAE **$2,549.17** | Mean of the absolute differences between observed and predicted values. | On average, an estimate was about $2,550 away from the actual charge in either direction. |
| RMSE **$4,610.65** | Square root of mean squared error, in the original charge units. | Big mistakes receive extra weight. This helps us spot the risk of costly misses. |
| Mean fold R² **0.8386** | Arithmetic mean of five test scores from the historical full-data folds. Fold SD was 0.0333. | The result across five splits was lower than on the single test. I would give the panel both numbers. |

**Use the actual errors to explain the distinction.** Half the forest’s test estimates were within about $1,081. The average absolute miss was $2,549.17. Large misses pulled RMSE up to $4,610.65. The largest observed absolute error was $19,998.83. None of those measures sets an upper limit on future errors.

**Keep three evaluations separate.** The 268-row holdout is one random split. The original unshuffled five-fold check uses all 1,337 records, including that holdout. A later shuffled five-fold check used only the original 1,069 training rows and gave mean forest R² of 0.8221. All three draw on the same source. The original test cleared the historical target of 0.85, while both five-fold means fell short.

## What the follow-up established

- **Benchmark.** The forest reduced holdout MAE by $1,627.88 against linear regression. Dividing by $4,177.05 gives a 39.0% reduction. That measures an improvement in prediction. The project documented no financial saving.
- **Uncertainty.** The approximate 95% paired interval for the gain was $1,179.67 to $2,077.24. The bootstrap drew 5,000 samples with replacement from the 268 test rows, keeping each model’s error for a row together. It checks sensitivity to the particular records tested. It excludes uncertainty from retraining, model selection and changes in population.
- **Alternative.** Boosting reduced holdout RMSE by $326.71 and lowered RMSE in both five-fold exercises. Its $6.98 MAE advantage had an interval spanning zero. In plain English, boosting looks promising for large mistakes, while average misses were very close on this test.
- **Subgroups.** On the holdout, forest signed errors averaged +$785 for smokers and −$521 for non-smokers. The model tended to underestimate one group and overestimate the other. The dashboard’s subgroup table uses a different calculation. Across all five full-data folds, the average absolute misses were $2,211 and $2,773 respectively. These descriptive differences cannot establish fairness.
- **Importance.** Shuffling smoking status increased test MAE by $7,872 on average. In plain English, the model relied heavily on smoking information. No individual saving can be calculated from that exercise.

## If the panel asks which result matters most

> I would lead with the dollar error and the simple benchmark because they explain the value of the model. I would then show the large misses and the subgroup checks. Those results set the limits on what I would recommend to a decision-maker.

[Holdout and pooled results](../reports/machine_learning_validation/model_comparison.csv) · [Fold results](../reports/machine_learning_validation/cross_validation_results.csv) · [Subgroup evidence](../reports/machine_learning_validation/subgroup_performance.csv) · [Feature importance](../reports/machine_learning_validation/feature_importance.csv)
