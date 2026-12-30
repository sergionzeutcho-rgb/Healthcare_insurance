# How far can these predictions be trusted?

**Decision.** Use this project to demonstrate analysis and model evaluation. It estimates the recorded charge field in a particular file. The evidence cannot support an insurance quotation, an eligibility decision or an intervention budget.

[Validation report](machine_learning_validation_report.md) · [Full error results](model_comparison.csv) · [Group comparisons](subgroup_performance.csv)

| Issue | Technical explanation | Plain English for a decision-maker |
|---|---|---|
| Sample size | 1,337 records support internal comparisons. The test contains 268 cases, including only six with BMI below 18.5. | A few unusual cases can change the result for a small group. |
| Selection and coverage | The repository cites a Kaggle source. The original recruitment, weighting, period, policy definitions and degree of representativeness are unverified. Ages span 18–64. | We cannot assume these records reflect today's customers, the UK population, children or older adults. |
| Independence | One exact repeat was removed in v1. Two test profiles also occur in training with different charges. No person or household IDs exist for grouped splitting. | Similar details may belong to different people. We cannot rule out repeated observations of the same person. |
| Generalisation | The same historical sample supplies the holdout and folds. No independent population, later period or prospective outcomes were available. Changes in treatment, inflation or policy coverage could alter the relationships. | A good result on these records gives no guarantee for the next year or another organisation. |
| Missing context | The six features exclude diagnoses, treatment history, coverage terms and utilisation. The target lacks an established duration and premium definition. | Two people with similar profiles may need very different care. A recorded medical charge is not a price to offer. |
| Individual uncertainty | Forest test MAE was $2,549.17. Nineteen misses exceeded $10,000 and the largest reached $19,998.83. No individual prediction interval was calibrated. | An estimate should never be presented as a promise or as accurate within a fixed dollar amount. |
| Large observations | The three largest test errors contributed 17.85% of forest squared error. Capping the highest 11 training targets reduced holdout MAE by $28.81 in a diagnostic refit. | Large charges influence the result. Removing difficult cases could hide the very costs that matter to a decision-maker. All main results retain them. |
| Choices of measure | The forest had the smallest median miss. Boosting had lower RMSE. Linear Regression made fewer errors over $10,000 on the single holdout than either tree method. | Choose the type of mistake that matters before selecting a model. A single league table cannot represent every decision. |
| Group performance | Forest out-of-fold MAE was $2,773 for non-smokers and $2,211 for smokers. Performance differs across age and BMI bands too. Within-group R² depends on charge spread. | A strong overall result can conceal weaker performance for some people. Small groups need additional evidence. |
| Fairness and privacy | Sex, age, BMI, smoking and region may encode social or health inequalities. Low permutation importance for one field does not exclude proxy effects. Group error summaries are descriptive and incomplete. | A model could disadvantage people even if the average looks good. Avoid using personal health profiles for automatic decisions. Report only necessary aggregate information. |
| Model behaviour | Tree partitions produce sharp changes. At BMI 30 and 31 the forest's average prediction on smoker profiles moved from $28,030 to $40,051. The groups have different covariate distributions. | A small input change may trigger a large model jump. This does not establish a medical threshold or the effect of weight change. |
| Causal interpretation | Permuting an input measures model reliance. Fixed-input profiles do not identify treatment effects. There are no quit dates, treatment assignments or follow-up. | The estimates cannot tell us how much a person would save by quitting smoking. |
| Selection uncertainty | The holdout was already known when the new comparison was designed. The paired bootstrap keeps fitted models fixed and assumes independent rows. | The comparison helps decide what to investigate next. A fresh evaluation is needed before treating the ranking as settled. |

## Conditions for a future operational evaluation

These are proposals for later work. None was performed in Phase 3.

1. **Define the outcome and decision.** Confirm charge period, coverage, currency, intended population and relative cost of overestimation and underestimation. In everyday terms, agree what the estimate will be used for and what a serious mistake would look like.
2. **Test on new records.** Use a separately sourced, representative later sample, with grouping by person where appropriate. This checks whether performance travels beyond the original file.
3. **Check errors where they matter.** Assess signed and absolute errors, high-cost cases, calibration and relevant groups with adequate sample sizes. Check whether estimates are consistently too high or low for particular people.
4. **Review use and governance.** Obtain appropriate privacy, ethical, legal and domain review, establish human review and a route to challenge a decision, and monitor drift. Someone must be accountable when data change or a prediction is wrong.

For the interview, distinguish between a working demonstration, a reproducible internal comparison and evidence of suitability for live decisions. This project demonstrates the first two.
