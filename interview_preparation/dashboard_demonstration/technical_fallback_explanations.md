# Technical answers and demonstration recovery

## If the screen fails

Give the problem one brief attempt, then continue with the evidence. Keep these [five local screenshots](../../reports/dashboard/screenshots/) available before sharing your screen.

| Problem | Immediate action | What to say |
|---|---|---|
| Hosted link fails, loads slowly or shows six pages | Switch to the pre-opened local five-page app. Check **Validated dataset · v2**. Avoid switching between versions during the comparison. | “I’ll use the reviewed local version. It shows the original results alongside the later checks.” |
| Internet drops but the interview continues | Use the running local app and its bundled files. If local files are unavailable, use the offline screenshots. | “I’ve kept the evidence locally, so I can take you through the same comparison.” |
| Streamlit freezes or reports a verification error | Switch immediately to the saved overview, regional and model images. Do not bypass the validation check or present a screenshot as a live calculation. | “The application hasn’t loaded reliably. These are saved views from the checked run. I’ll use them to explain the findings.” |
| A filter gives no results or a different count | Select **Show all records** or **Reset filters**. Confirm 1,337 before selecting **Smoker status → Yes**. If the count still differs, use the saved image. | “I’ll clear the selection so the denominator is visible.” |
| Screen sharing fails, or the call disconnects | If audio remains, give the spoken close below. If disconnected, rejoin through the interview invitation. On return, check the time with the chair and resume at the regional result. | “I can summarise the two checks while the screen reconnects.” |

**Offline order**  
[Overview](../../reports/dashboard/screenshots/overview.png) → [274 smokers](../../reports/dashboard/screenshots/exploration.png) → [Regional tests](../../reports/dashboard/screenshots/regions.png) → [Model comparison](../../reports/dashboard/screenshots/model.png) → [Fictional profile](../../reports/dashboard/screenshots/prediction.png).

**Without a screen**  
“The regional evidence became less convincing when the analysis allowed for different levels of variation. My forest reduced average error by 39% compared with linear regression, yet 19 estimates missed by over $10,000. That’s why I’d be cautious about individual decisions.”

For a local restart outside the timed demonstration, use the [setup instructions](two_minute_walkthrough.md#before-the-interview). Running the original training script or notebook save cell is unnecessary and could overwrite the original model.

## If a statistician asks for the detail

### Smoking and charges

**In simple terms**  
“The average difference is large. Even the lower end of the estimated range is over $22,000. That range concerns group averages. It cannot predict one person’s saving.”

**Technical insight**  
There were 274 smokers and 1,063 non-smokers. Mean charges were $32,050.23 and $8,440.66 respectively. The two-sided Welch t-test allows unequal variances and unequal sample sizes. The mean difference was $23,609.57, with a 95% confidence interval of $22,190.79 to $25,028.35. The test gave t = 32.74 with about 312 degrees of freedom and p < 0.001. The records are assumed independent. The dataset cannot verify independence or representative sampling.

### Regional ANOVA sensitivity

**In simple terms**  
“The four averages differ in the sample. The largest gap is about $2,388. The evidence that the difference extends beyond this sample depends on how we account for the spread within each region.”

**Technical insight**  
Analysis of variance tests the joint hypothesis that all four means are equal. Classical ANOVA gave p = 0.0328. A median-centred Levene test, also called Brown–Forsythe, gave p = 0.000869 for equality of variances. That checks spread, a different question from equality of means. Welch ANOVA allows unequal variances and gave p = 0.0535. Both results sit near 0.05. None of the six pairwise Welch tests passed Holm adjustment for multiple comparisons. The smallest adjusted p was 0.0862.

**If asked what a p-value means**  
“Assuming equal regional means and the test assumptions, it’s the probability of a result at least this extreme. It doesn’t give the probability that the regions are equal.”

### BMI and smoking

**In simple terms**  
“The original model used one average relationship for everyone. Allowing separate relationships showed a much stronger link among smokers.”

**Technical insight**  
The original additive regression estimated $339.25 per BMI unit. A later exploratory interaction model allowed the slope to differ by smoking status, adjusting for age, sex, children and region. The smoker slope was $1,466.65 per unit, with a 95% interval of $1,347.42 to $1,585.87. The non-smoker slope was $23.58, with an interval of −$20.74 to $67.89. HC3 standard errors allow for unequal error variance. These cross-sectional estimates cannot identify a causal effect of changing BMI.

### Model comparison

**In simple terms**  
“Each method faced the same test cases. The forest was much closer than a simple linear model on average. Boosting deserves another look, especially if large misses matter.”

**Technical insight**  
The original random split used seed 42, with 1,069 training and 268 test rows. The forest averages 400 trees. The follow-up comparisons fitted categorical encoders within each training split. Inputs were age, sex, BMI, children, smoking status and region. The outcome was the recorded charge.

| Method | Test R² | MAE in USD | RMSE in USD | Misses over $10,000 |
|---|---:|---:|---:|---:|
| Training mean | −0.0084 | $9,861.80 | $13,612.43 | 91 |
| Linear regression | 0.8069 | $4,177.05 | $5,956.34 | 16 |
| Original Random Forest | 0.8843 | $2,549.17 | $4,610.65 | 19 |
| Gradient Boosting | 0.9001 | $2,542.19 | $4,283.93 | 17 |

- **R²** compares squared errors with predicting the test mean. A negative score means larger total squared error than that reference. The baseline model predicts the training mean, which can differ from the test mean.
- **MAE** averages absolute misses in dollars. The forest’s reduction relative to linear regression was about $1,628 divided by $4,177, or 39.0%.
- **RMSE** is the square root of mean squared error. Large misses carry more weight. The forest’s largest observed miss was $19,998.83. Future misses could be larger.
- **Residual** means actual charge minus predicted charge. Above zero on the residual chart indicates an underestimate. Above the diagonal on the actual-versus-predicted chart indicates an overestimate because predicted charge is on the vertical axis.
- **Uncertainty in the comparison** came from resampling the same test rows in pairs across models 5,000 times. The 95% bootstrap interval for boosting’s MAE gain over the forest was −$190.81 to $219.16. It includes zero and excludes uncertainty from retraining.

### Validation, leakage and subgroup differences

**In simple terms**  
“The results changed across groups and different splits of the same data. I’d want a fresh sample before relying on the model elsewhere.”

**Technical insight**  
The original five unshuffled folds across all 1,337 records gave a mean forest R² of 0.8386. This exercise reused the original test rows. Two holdout profiles matched training inputs but had different charges. No target field entered the predictors. Without IDs, record-level splitting cannot guarantee person-level separation.

Under **Subgroups**, each record was predicted by a fit excluding that record. Pooling those five sets of predictions gave MAE of about $2,773 for non-smokers and $2,211 for smokers. These are descriptive checks. They do not establish fairness. The sampling process and charge period are unknown.

## Evidence to open after the demonstration

- [Statistical validation](../../reports/statistical_validation/statistical_validation_report.md) and [test results](../../reports/statistical_validation/statistical_test_results.csv)
- [Model evaluation](../../reports/machine_learning_validation/machine_learning_validation_report.md), [comparison](../../reports/machine_learning_validation/model_comparison.csv) and [subgroup results](../../reports/machine_learning_validation/subgroup_performance.csv)
- [Data quality checks](../../reports/data_quality/data_validation_results.csv) and [dashboard testing](../../reports/dashboard/dashboard_testing_report.md)
