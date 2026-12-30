# Healthcare insurance charges | Statistical validation

**Phase 2 · 30 December 2026 · Repository snapshot `0076e41`**

[Methods and reproducible calculations](methodology_and_limitations.md) · [Descriptive statistics](verified_statistics.csv) · [Tests and confidence intervals](statistical_test_results.csv)

## What the evidence supports

**Smoking status showed the largest observed difference in mean charges among the comparisons examined.** The 274 records marked as smokers averaged **$23,609.57 more** than the 1,063 non-smoker records. The 95% confidence interval for the difference was **$22,190.79 to $25,028.35**. The data cannot establish what an individual would save by quitting.

**The regional finding is sensitive to the test used.** The original ANOVA reproduced at p = 0.0328. Regional variability differed, and the unequal-variance alternative gave p = 0.0535. None of the six individual comparisons reached 0.05 after adjustment. Report the observed differences with this uncertainty.

**BMI needs two separate explanations.** Mean BMI was similar across smoking groups. However, the relationship between BMI and charges was much steeper among smokers. The original adjusted estimate of $339.25 per BMI unit reproduces under a shared-slope assumption. An exploratory interaction analysis shows why applying it equally to both groups would mislead.

These findings concern records in the supplied dataset. They do not demonstrate savings, pricing suitability, external validity or a causal response to an intervention.

## 1. Data reconciliation and descriptive statistics

I rebuilt the analysis sample from the [raw file](../../data/v1/raw/insurance.csv), retained the first occurrence of each exact row and checked the result against the [processed file](../../data/v1/processed/insurance_clean.csv). The seven source fields, record order and three historical derived fields matched. There were **1,338 raw rows, one exact repeat, 1,337 retained rows and no missing cells**. No record was excluded for high charges. Without a unique identifier, the duplicate decision is an assumption about records.

| Variable | Mean | Sample SD | Minimum | Q1 | Median | Q3 | Maximum |
|---|---:|---:|---:|---:|---:|---:|---:|
| Age, years | 39.22 | 14.04 | 18 | 27 | 39 | 51 | 64 |
| BMI, kg/m² | 30.66 | 6.10 | 15.96 | 26.29 | 30.40 | 34.70 | 53.13 |
| Children | 1.10 | 1.21 | 0 | 0 | 1 | 2 | 5 |
| Charges, USD | 13,279.12 | 12,110.36 | 1,121.87 | 4,746.34 | 9,386.16 | 16,657.72 | 63,770.43 |
| At least one child, 0/1 | 0.5714 | 0.4951 | 0 | 0 | 1 | 1 | 1 |

Charges were right-skewed (sample skewness 1.515). The middle half spanned $11,911.37. The median is a useful description of a typical record. The mean remains relevant when comparing average expenditure. Of 1,337 charges, 1,064 fell between $1,000 and $20,000, three exceeded $60,000 and 139 exceeded the upper IQR screening fence of $34,524.78. A high charge alone does not indicate an error.

| Recorded field | Counts in the processed sample |
|---|---|
| Sex | Female 662, male 675 |
| Smoking | No 1,063, yes 274 (20.49%) |
| Children | 0 for 573, 1 for 324, 2 for 240, 3 for 157, 4 for 25 and 5 for 18 |
| Age band | 18–25 305, 26–35 268, 36–45 264, 46–55 284, 56–65 216 |
| Historical BMI category | Underweight 21, normal 226, overweight 386, obese 704 |

The ETL bins place one BMI of 18.5, two of 25 and two of 30 in the category below the one described in the ETL comments. The figures above reproduce v1 exactly. The tests use continuous BMI, so those five labels do not enter the fitted models. All category frequencies, raw summaries and subgroup distributions are in the descriptive CSV.

## 2. Smoking and charges

| Smoking status | Records | Mean USD | SD USD | Median USD | Skewness |
|---|---:|---:|---:|---:|---:|
| Yes | 274 | 32,050.23 | 11,541.55 | 34,456.35 | 0.128 |
| No | 1,063 | 8,440.66 | 5,992.97 | 7,345.73 | 1.538 |

The smoker-group variance was 3.71 times the non-smoker variance. The median-centred Levene test gave F(1, 1335) = 332.47, p = 1.67 × 10⁻⁶⁶. Welch’s method accommodates unequal variances and unequal group sizes. Both samples are sizeable, though the non-smoker distribution is skewed. Independence cannot be established from the file.

| Quantity | Independently reproduced or calculated |
|---|---:|
| Mean difference, yes minus no | $23,609.57 |
| Standard error | $721.07 |
| Welch t and degrees of freedom | 32.7423 on 311.8774 df |
| Two-sided p-value | 6.2617 × 10⁻¹⁰³ |
| 95% confidence interval for the mean difference | $22,190.79 to $25,028.35 |
| Mean ratio | 3.7971, or 279.71% higher |
| Difference between sample medians | $27,110.62 |
| Hedges’ g, pooled SD convention | 3.1585 |

The raw dollar gap is the clearest measure of magnitude. The standardised gap depends on the choice of denominator because the group spreads differ. The median comparison also shows substantial separation. Neither comparison follows the same people through a change in smoking status.

## 3. Correlations

The six Pearson coefficients reproduce the notebook matrix. The intervals, rank correlations and multiplicity checks are additional analyses. The intervals are pointwise and approximate.

| Pair | Pearson r | 95% interval | Holm p, six Pearson tests | Spearman ρ |
|---|---:|---:|---:|---:|
| Age and charges | 0.2983 | 0.2487 to 0.3464 | 4.19 × 10⁻²⁸ | 0.5335 |
| BMI and charges | 0.1984 | 0.1463 to 0.2494 | 1.23 × 10⁻¹² | 0.1196 |
| Children and charges | 0.0674 | 0.0138 to 0.1206 | 0.0412 | 0.1322 |
| Age and BMI | 0.1093 | 0.0561 to 0.1620 | 0.000247 | 0.1079 |
| Age and children | 0.0415 | −0.0121 to 0.0949 | 0.2580 | 0.0558 |
| BMI and children | 0.0128 | −0.0409 to 0.0663 | 0.6412 | 0.0156 |

Age had the strongest marginal linear association with charges among these three numeric predictors. Its rank correlation was larger. This distinction matters because ranks and dollar amounts describe different aspects of the relationship. The very small children–charges correlation illustrates how statistical detectability can coexist with a weak linear relationship. None of these correlations adjusts for other variables.

## 4. Regional variation

| Region | Records | Mean USD | Median USD | SD USD | Smoker share |
|---|---:|---:|---:|---:|---:|
| Northeast | 324 | 13,406.38 | 10,057.65 | 11,255.80 | 20.68% |
| Northwest | 324 | 12,450.84 | 8,976.98 | 11,073.13 | 17.90% |
| Southeast | 364 | 14,735.41 | 9,294.13 | 13,971.10 | 25.00% |
| Southwest | 325 | 12,346.94 | 8,798.59 | 11,557.18 | 17.85% |

Southeast had the highest mean and Northeast the highest median. The largest observed mean gap, Southeast minus Southwest, was $2,388.47. Smoking prevalence also varied across regions. Composition is one possible explanation for differences in unadjusted averages.

| Analysis | Result | Interpretation |
|---|---|---|
| Original one-way ANOVA | F(3, 1333) = 2.9261, p = 0.03276 | Crosses the historical 5% threshold under equal variances. |
| Median-centred Levene test | F(3, 1333) = 5.5535, p = 0.000869 | Evidence against equal regional variances. |
| Welch ANOVA | F(3, 740.42) = 2.5662, p = 0.05349 | The unequal-variance check does not cross 5%. Equality remains unproven. |
| Magnitude | η² = 0.00654, ω² = 0.00430 | About 0.65% of sample charge variation lies between regional means. |
| Six exploratory Welch comparisons | Smallest Holm p = 0.08623 | No pair reaches the family-wise 5% threshold. |

All four distributions were right-skewed (sample skewness 1.25–1.68). Group sizes were fairly balanced, but unequal spread makes the conclusion method-sensitive. For Southeast versus Southwest, the unadjusted p-value was 0.01437, rising to 0.08623 after Holm correction. Report both the observed gap and uncertainty. The adjusted regression questions in section 5 differ from this comparison of raw means.

## 5. Multiple regression and smoking–BMI analysis

### Original additive model

The original model used all 1,337 observations and eight slopes. It reproduced **R² = 0.75075**, adjusted R² = 0.74925 and F(8, 1328) = 499.99. These describe fit to the same observations used to estimate the model. The table gives the original confidence intervals alongside a sensitivity check using heteroscedasticity-consistent HC3 standard errors.

| Term | Estimate USD | Original 95% interval | HC3 95% interval | HC3 p |
|---|---:|---:|---:|---:|
| Intercept | −11,936.56 | −13,875.21 to −9,997.90 | −13,998.58 to −9,874.54 | <0.001 |
| Age, per year | 256.76 | 233.40 to 280.13 | 233.26 to 280.27 | <0.001 |
| BMI, per unit | 339.25 | 283.12 to 395.38 | 276.70 to 401.80 | <0.001 |
| Children, per child | 474.82 | 204.30 to 745.34 | 217.69 to 731.95 | 0.000303 |
| Smoker vs non-smoker | 23,847.33 | 23,036.44 to 24,658.21 | 22,713.20 to 24,981.45 | <0.001 |
| Male vs female | −129.48 | −783.13 to 524.16 | −787.11 to 528.15 | 0.6994 |
| Northwest vs Northeast | −349.23 | −1,284.64 to 586.18 | −1,305.33 to 606.88 | 0.4738 |
| Southeast vs Northeast | −1,035.27 | −1,974.68 to −95.85 | −2,022.87 to −47.66 | 0.0399 |
| Southwest vs Northeast | −960.08 | −1,898.01 to −22.16 | −1,868.39 to −51.77 | 0.0383 |

The conventional BMI standard error was $28.61, t = 11.8572, p = 6.72 × 10⁻³¹. HC3 increased the standard error to $31.88. The positive shared slope remains detectable, but this model constrains smokers and non-smokers to have the same BMI slope. The adjusted smoking difference and the unadjusted Welch difference answer different questions.

### Diagnostics

- **Residual spread.** Residual SD was $9,103.85 for smokers and $4,968.05 for non-smokers. The Koenker–Breusch–Pagan test gave LM(8) = 121.57, p = 1.57 × 10⁻²². This supports reporting HC3 uncertainty.
- **Residual shape.** The median residual was about −$980. Moment skewness was 1.211 and kurtosis 5.646. Jarque–Bera = 716.55, p = 2.53 × 10⁻¹⁵⁶. Normal errors are a poor description. A near-zero mean residual follows from fitting an intercept and cannot establish unbiased future predictions.
- **Model form and influence.** The additive fit generated 20 negative fitted charges. Cook’s distance exceeded 4/n for 85 observations, with maximum 0.01985. These are review flags. All observations stayed in the model.
- **Multicollinearity.** Individual VIFs ranged from 1.004 to 1.652 (BMI 1.107). These show limited variance inflation. The unscaled condition number of 311.26 also reflects predictor units and the intercept.

### Additional investigation of BMI and smoking

Mean BMI was 30.708 for smokers (SD 6.319) and 30.652 for non-smokers (SD 6.046). The difference was 0.0566 kg/m², 95% CI −0.7776 to 0.8908, Welch t(411.17) = 0.1334, p = 0.8940. Point-biserial r = 0.00375. The evidence does not support a claim that smokers generally have higher BMI in this sample. This is not an equivalence test.

The within-group BMI–charge correlations were **0.8065 for smokers** and **0.0841 for non-smokers**. To examine whether the adjusted slopes also differ, I added a smoking × (BMI − 30) term to the original specification. This exploratory analysis uses the same observations and controls.

| Adjusted charge association per BMI unit | Estimate USD | HC3 95% interval | Two-sided p |
|---|---:|---:|---:|
| Non-smokers | 23.58 | −20.74 to 67.89 | 0.2969 |
| Smokers | 1,466.65 | 1,347.42 to 1,585.87 | 5.67 × 10⁻¹⁰⁷ |
| Difference in slopes | 1,443.07 | 1,318.91 to 1,567.23 | 2.27 × 10⁻⁹⁷ |

The difference in slopes is directly tested. At BMI 30 the fitted smoking contrast was $22,876.51. The interaction model's in-sample R² was 0.84081. Its variance test gave p = 0.3422, though its residuals remained strongly right-skewed (moment skewness 2.527). An improved in-sample fit does not establish linearity within each group, external performance or a causal effect of changing BMI.

The joint HC3 test of the three regional indicators gave p = 0.1040 in the additive model and p = 0.00398 with the interaction. These conditional results depend on the chosen model. They do not override the Welch comparison of unadjusted regional means. Reporting only favourable individual region coefficients would conceal this sensitivity.

## 6. Audit of the notebook’s prediction statistics

The notebook’s original procedure was replayed in memory with no tuning or changes to the saved model. The 1,069 training and 268 holdout observations gave **R² 0.884314, MAE $2,549.17 and RMSE $4,610.65**. The largest observed absolute error was **$19,998.83**. This is a sample maximum. There is no guaranteed upper limit for a future error.

The five full-data fold R² values were 0.85353, 0.77760, 0.87287, 0.83107 and 0.85769. The mean was **0.83855** and fold SD **0.03328**. The holdout cleared the project's 0.85 R² target, while the fold mean fell below it. The two checks reuse the same dataset.

Actual minus predicted charges averaged −$228.34, with a median of −$733.27 and sample skewness of 2.23. Error SD rose from $4,018.99 in the lowest quarter of predicted charges to $5,551.16 in the highest. Mean signed errors were +$784.60 for smokers (60) and −$520.53 for non-smokers (208). These are descriptive differences. They warrant further checks before making claims about calibration or fairness.

## 7. Discrepancies across the project

The location references below use the original [README](../../README.md), [dashboard](../../app/healthcare_app.py), [training script](../../src/v1/train.py) and [notebook](../../jupyter_notebooks/Healthcare_insurance.ipynb). The next section reviews the notebook in detail. Where a quantity cannot be identified from these records, no replacement estimate is supplied.

| Original statement or figure | Recalculation or evidence | Explanation | Recommended correction |
|---|---|---|---|
| README 51, 138–147 and dashboard 583–611 describe real policyholders and annual costs. BMI range 15–55. | 1,337 retained records. BMI 15.96–53.13. No person identifier or charge period. | The business scenario and input limits do not establish the sample frame or observation period. | Say “recorded charges in this dataset”. Distinguish slider bounds from observed values. |
| Dashboard 289 and 1275 give $13,270 average. | Raw $13,270.42, processed $13,279.12. Median $9,386.16. | The fixed figure matches the raw sample rounding. | Use the processed mean and show the median separately. |
| README 238, 639 and dashboard 148–150 give non-smokers $8,434 and gaps of $23,615 or $23,616. | Raw mean $8,434.27 and gap $23,615.96. Processed mean $8,440.66 and gap $23,609.57. Both smoker means $32,050.23. | The repeated record is in the non-smoker group. The displayed gap also varies by rounding or truncation. | Use one processed cohort and round only at display time. The rounded 280% relative difference still holds. |
| Dashboard 920–922 reports correlations 0.299, 0.198 and 0.068 for age, BMI and children. | Raw 0.299008, 0.198341, 0.067998. Processed 0.298308, 0.198401, 0.067389. | Fixed text matches rounded raw values and remains fixed under filtering. | Recompute for each selection. Mark undefined correlations when a field is constant. |
| Dashboard 774–791, 843, 863–890 and 1025–1028 keep the same distribution, smoking and regional claims under filters. | In the full data, 212 of 273 charges above $20,000 are smoker records. No medical conditions field exists. Full-sample ranking is in section 4. | Filtered samples can have different patterns or only one group. The code sometimes names fixed regions even after sorting. | Identify the current extrema and group counts dynamically. Suppress comparisons lacking support and remove the medical-condition attribution. |
| ETL comments and dashboard 190 disagree on whether BMI 25 is normal. | Five boundary discrepancies at 18.5, 25 and 30. | Right-closed bins assign boundary values to the lower band. | Document historical counts and correct the bins in a future version with boundary tests. |
| README 676–677 gives BMI CI $323.80–$354.70 and R² 0.753. | Conventional CI $283.12–$395.38 and R² 0.750748. HC3 CI $276.70–$401.80. | The README figures do not follow from the saved fit. Their origin is unconfirmed. | Cite the reproduced conventional figures and label the HC3 check separately. |
| Dashboard 511 states a $255 annual age effect. | Original adjusted age slope $256.76 per year of age. | A cross-sectional comparison cannot measure a person's annual cost trajectory. | Describe a conditional association between records of different ages. |
| README 240 and dashboard 153, 237, 1061–1092, 1131 and 1168 give 99.9% or 96.7% certainty. | Welch p = 6.26 × 10⁻¹⁰³, ANOVA p = 0.03276, additive BMI p = 6.72 × 10⁻³¹. | One minus p is not the probability a finding is true. | Report estimates, uncertainty, the test and its assumptions. |
| README 284–287 and dashboard 1117–1134 use regional significance to justify local pricing. | Raw gap $2,388.47, Welch ANOVA p = 0.05349, minimum Holm p = 0.08623. | Evidence varies under plausible assumptions. No local price or provider data were measured. | Retain the descriptive ranking and avoid pricing attribution. |
| README 261–272 and dashboard 185–213, 1157–1203 imply a uniform $339 increase and savings from lowering BMI. | $339.25 is the constrained additive slope. Exploratory slopes are $23.58 and $1,466.65. | A shared slope hides the interaction. Cross-sectional comparisons cannot estimate within-person changes. | Present both specifications and avoid intervention savings. |
| README 249–252, 366–373 and dashboard 316–571, 1540–1553 project quit savings, programme returns, retention and break-even dates. | None is estimable. Even the stated example gives 100 × 10% × $23,616 = $236,160 arithmetically, versus the stated $2.36 million. | No intervention, follow-up, programme expenditure or retention outcomes exist. Changing a model input compares profiles. | Withdraw the financial projections. The arithmetic check is not a savings estimate. Describe a hypothetical profile comparison only. |
| README 307 and dashboard 1231–1265 use 88.4% accuracy and $4,611 maximum error. Training script describes R² on a 0–1 scale. | R² 0.8843, RMSE $4,610.65, largest observed absolute error $19,998.83. | R² compares squared error to a mean benchmark and can be negative. RMSE weights large errors heavily. | Label R², MAE and RMSE explicitly. Avoid accuracy percentages and guarantees. |
| Dashboard 289–290 and 1275–1276 describes 19% average deviation. | Test MAE divided by overall mean = 19.20%. Mean absolute percentage error on the test rows = 35.18%. | A ratio of aggregate quantities differs from averaging individual percentage errors. | Prefer dollar MAE or state the denominator and sample used. |
| Dashboard 1307–1310 hardcodes NW, SE, NE, SW importances 0.0083, 0.0070, 0.0052, 0.0015 and male/female 0.0040/0.0019. | Replayed values 0.00559, 0.00514, 0.00485, 0.00375 and 0.00434/0.00429 respectively. | These six values differ from the reproduced model. The first five ranked values agree at displayed precision. | Extract all labels and values from the matching fitted pipeline. |
| README 239, 329 and dashboard 154, 416 attribute 60% of costs to smoking, 3% to region and rank age fourth. | Grouped impurity shares are smoking 59.85%, BMI 21.34%, age 13.76% and region 1.93%. | Age ranks fourth among encoded columns, third after grouping. Importances neither partition charge variance nor estimate causal effects. | Give the grouping rule and identify the importance measure. |
| README 586–590 and dashboard 266–282, 1450–1486 assert calibration, no bias, industry leadership and readiness. | Section 6 shows varying errors and a fold mean below 0.85. No external comparison or prospective validation exists here. | A single internal test and residual plots cannot establish these claims. | Describe a prototype evaluated internally and state the limits of individual predictions. |

## 8. Notebook statement review

Cell numbers are **zero-based positions** in the notebook JSON, including Markdown. Repeated assertions are grouped below. Headings, separators and directory setup without statistical claims are omitted. **Correct** means the calculation or definition holds as stated. **Qualify** identifies a necessary condition or narrower interpretation. **Incorrect** marks a contradiction. **Unsupported** means the evidence cannot establish the claim.

| Cells and original statement | Assessment and check | Explanation and recommended wording |
|---|---|---|
| 1, 46, 55. Directional alternatives for smoking and BMI. | **Qualify.** Cells 48 and 56 use two-sided tests. Regional equality versus at least one different mean is correct. | Report two-sided inference and then the positive direction. Preserve the historical test choice. |
| 2–3. Seven features, sufficient sample size, well-documented data, production and ROI goals. | **Qualify / unsupported.** Six predictors and one outcome. Size alone does not establish power, coverage or external validity. | Present the commercial requirements as a case study. Separate objectives from demonstrated results. |
| 15–18, 20–30. Cleaned input, data types, missing values, duplicate checks, ranges and about 1,338 observations. | **Correct with qualification.** Saved checks match 1,337 × 10. There are 1,338 raw rows. No missing cells or remaining exact repeats. | Specify the stage. A head preview and range check do not validate all values. The setup mentions seaborn and formal normality tests beyond the imports shown. |
| 34. Mean, median, variance, SD, quartiles and illustrative charges. | **Correct with qualification.** The example mean $21,000 and median $8,000 are correct. | Distinguish population variance from sample variance. Lower unconditional spread does not guarantee better predictions. The one-SD example assumes normality. |
| 35. Probability rules, Gaussian rule, skewness and sample size of 30. | **Correct / qualify.** Addition, conditional multiplication and the normal empirical rule are valid under their conditions. The 20% example is illustrative. Actual smoking prevalence is 20.49%. | Mean above median is a clue to skew, not a universal rule. The central limit theorem needs conditions such as independent sampling and finite variance. No universal n = 30 cutoff guarantees valid inference. |
| 36. Nulls, alternatives, α, p-values, confidence and practical significance. | **Qualify.** The conditional tail definition and fail-to-reject rule are sound. The illustrative $22,500–$24,500 interval differs from $22,190.79–$25,028.35. | Keep examples separate from outputs. Explain repeated-sampling coverage, conditional evidence and magnitude. Statistical significance does not measure the probability of chance or practical value. |
| 37–43. Distribution, smoker comparison, scatter and correlation matrix. | **Correct.** The full saved descriptive tables, group statistics and numeric correlation matrix match. | Describe a sample, use units and specify Pearson correlation. Visual patterns motivate analysis without establishing cause. |
| 44–45. Highest and lowest regions and a modest $2,388 range. | **Correct with qualification.** The observed ranking and rounded difference match. | The map is schematic. Its colour scale is relative and its labels are hardcoded. Use the group table to compare magnitudes. |
| 46–50. Welch addresses unequal variances. Regression would give the same conclusion. | **Correct / qualify.** The reproduced t-statistic and p-value match. | An unadjusted binary regression reproduces the gap. Conventional pooled standard errors or added covariates can change inference. Define p using results at least as extreme under the null. |
| 46, 51–54. ANOVA controls comparisons and identifies a meaningful regional difference. | **Qualify.** F and p match. The magnitude is small and variance sensitivity matters. | One omnibus test asks whether all means are equal. It does not identify pairs, protect unadjusted follow-ups or establish practical importance. A categorical OLS omnibus test agrees under the same conventional assumptions. |
| 55. Smokers tend to have higher BMI, making smoking a demonstrated confounder. | **Unsupported.** Gap 0.0566, p = 0.8940. | Treat smoking as a relevant covariate and possible effect modifier. The sample gives little evidence of a marginal BMI difference. |
| 55–58. Dummy coding, intercept, adjusted BMI coefficient and control of confounding. | **Correct / qualify.** All nine coefficient rows reproduce at reported precision. Reference coding avoids exact dummy collinearity. | Other collinearity and omitted confounders remain possible. Report an adjusted association under the additive model. BMI is continuous and need not be dichotomised. |
| 59–63. Regression for a continuous target, 80/20 split, pipeline, 400 trees and metrics. | **Correct.** All three holdout metrics match. | Encoding is fitted on training observations. This addresses preprocessing leakage only. Unknown categories receive all-zero encodings in their feature block. MAE uses absolute errors. |
| 60, 74. Forests capture interactions, resist outliers, outperform linear alternatives and average away bias. | **Qualify / unsupported.** Trees can represent interactions. No comparable predictive evaluation of alternatives exists in the notebook. | Averaging can reduce variance. Extreme responses still affect squared-error splits and leaf means. Ordinary least squares does not inherently require scaling. Suitability depends on evaluation. |
| 64–65. A point above the diagonal means underprediction. A Q–Q plot is a normality test. | **Incorrect.** Actual charges are horizontal and predictions vertical. | Above the line means overprediction. Below means underprediction. A Q–Q plot is a graphical diagnostic. Forest prediction does not require normal errors. |
| 66. Slight skew, unbiased errors, more spread among smokers and at high predicted charges. | **Mixed.** Skew 2.23 and median −$733.27 contradict a simple symmetric account. SD $4,914.79 for smokers versus $4,493.00 for non-smokers. Spread rose across prediction quarters. | The original uncoloured plot cannot identify smoking groups. Report the descriptive breakdown. A bell-shaped centre or near-zero mean does not prove calibration. |
| 67–69. Importances confirm significance and positive correlations. | **Incorrect interpretation.** The top five encoded importances reproduce. | Importance is unsigned and model-specific. It supplies neither a direction nor a statistical test. Group related indicators explicitly. |
| 70–72. Five folds demonstrate generalisation, with a 95% CI of 0.7720–0.9051. | **Incorrect interval / qualify.** All five scores, their mean and SD reproduce. The labelled bounds are mean ± two fold SDs. | Overlapping training sets make the fold scores dependent. Report mean, SD and observed range 0.7776–0.8729. The chart starts at 0.8 and hides the second fold. |
| 73. All three findings confirmed, clean data, strong calibration, external limitations and fairness concerns. | **Mixed.** Smoking gap and original adjusted BMI association reproduce. The regional result is sensitive. Missingness and duplicate checks pass. | Preserve the cautions about selection, unmeasured history and fairness. No proof of calibration exists. More predictors might help, but an improvement is untested. |
| 73–74. Next steps, feature importance, model comparison and commercial usefulness. | **Qualify / unsupported.** Cell 68 already computes importances. The dashboard already compares hypothetical profiles. | Distinguish implemented features from proposed comparisons. No evidence demonstrates underwriting value, intervention returns or guaranteed accuracy. |

## 9. Verification record

The independent calculation reproduced the saved descriptive tables in cells 26, 38, 41 and 43, the tests in 48 and 52, all coefficient rows in 56, the three holdout metrics in 61 and all five scores in 71. The calculation appendix was rerun against **752 descriptive and diagnostic values and 73 statistical result rows**. The two CSV checks passed. Source data, notebook outputs, model, dashboard and deployment were left unchanged. The report records proposed corrections only.
