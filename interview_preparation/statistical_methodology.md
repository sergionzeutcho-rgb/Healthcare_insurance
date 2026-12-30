# Statistical methods | Answers for the panel

**Start with the decision.** “I used the size of the difference to explain why a finding might matter. I used uncertainty and sensitivity checks to decide how strongly I could defend it.”

The original capstone used descriptive statistics, Pearson correlations, a two-sided Welch t-test, one-way ANOVA and multiple linear regression. The later review reproduced those analyses and added the intervals, robustness checks and exploratory models described below. [Original notebook](../jupyter_notebooks/Healthcare_insurance.ipynb) · [Calculation appendix](../reports/statistical_validation/methodology_and_limitations.md)

## 1. What did the data represent?

**In simple terms** — “I could check the contents of the file. I couldn’t establish how representative it was of a wider population.”

The raw file contained 1,338 records, no missing cells and one exact repeat. Keeping its first occurrence left 1,337 records. The seven source fields and row order match the historical cleaned data. Later checks corrected five derived BMI labels at 18.5, 25 and 30. Numeric BMI and charges stayed fixed.

The analysis assumes independent records. There are no person identifiers, dates, sampling weights or cluster identifiers to verify that assumption or correct selection bias. The project uses USD. The file does not establish a charge period, premium or personal out-of-pocket payment.

## 2. What is typical, and how spread out are the charges?

**In simple terms** — “The middle record was about $9,400. A small number of high charges lifted the average to about $13,300.”

| Measure | What it adds | Evidence |
|---|---|---|
| Counts and proportions | State the denominator before interpreting percentages. | 274 of 1,337 records were marked as smokers, or 20.49%. |
| Mean and median | The mean uses every dollar. The median splits the ordered records in half. | $13,279.12 and $9,386.16. |
| Sample variance and standard deviation | Variance averages squared deviations using *n* − 1. Its square root gives the spread in the original units. | Charge standard deviation was $12,110.36. |
| Quartiles and interquartile range | The middle half lies between the 25th and 75th percentiles. Their difference is the IQR. | $4,746.34 to $16,657.72, an IQR of $11,911.37 using unrounded values. |
| Shape and unusual observations | Positive skew means a longer right tail. Excess kurtosis compares tail weight with the normal reference. | Skewness 1.515 and excess kurtosis 1.604. The upper screening fence, Q3 + 1.5 × IQR, was $34,524.78. All 139 charges above it were retained. |

A screening rule identifies records worth investigating. Deleting high charges merely because they are high would change the question and make large errors easier to overlook.

## 3. How large was the smoking difference?

**In simple terms** — “The average gap was about $23,600. The interval concerns the difference between group averages. It says nothing directly about the saving for one person.”

| Recorded status | Records | Mean charge | Sample standard deviation |
|---|---:|---:|---:|
| Smoker | 274 | $32,050.23 | $11,541.55 |
| Non-smoker | 1,063 | $8,440.66 | $5,992.97 |

**Original test.** The null hypothesis was equal population means. The two-sided alternative allowed either direction. Welch’s t-test estimates each group’s contribution to uncertainty separately. The smoker-group sample variance was 3.71 times as large. Unequal sample sizes and unequal spread make a pooled-variance test difficult to defend.

**Follow-up calculation.** Subtract the non-smoker mean from the smoker mean. The standard error is the square root of the sum of each group’s variance divided by its own sample size.

- Difference **$23,609.57** divided by standard error **$721.07** gives *t* = 32.74. Welch–Satterthwaite degrees of freedom are approximately 311.88.
- Two-sided *p* ≈ 6.26 × 10⁻¹⁰³. The 95% interval uses the appropriate t critical value times the standard error on either side of the estimate, giving **$22,190.79 to $25,028.35**.
- The mean ratio was 3.80 and the median gap was $27,110.62. Hedges’ *g* was 3.16 using a bias-corrected pooled standard deviation. This supplementary effect size depends on the choice of scale when spreads differ. The dollar gap is easier to interpret.

The groups are large enough to support an approximation for the means despite skew. Extreme charges, dependence and non-representative sampling remain concerns. A median-centred Levene test also found strong evidence of unequal spread. Welch’s test does not resolve confounding.

## 4. Did age, BMI and children move with charges?

**In simple terms** — “Age showed the clearest straight-line pattern among those three fields. The overall BMI figure hid a much stronger relationship in one group.”

| Comparison with charges | Pearson *r* | Spearman rank correlation |
|---|---:|---:|
| Age | 0.2983 | 0.5335 |
| BMI | 0.1984 | 0.1196 |
| Children | 0.0674 | 0.1322 |

Pearson measures linear association in the original values. The review used Fisher’s transformation for approximate confidence intervals and Spearman ranks to check whether the ordering showed a different pattern. Skew, ties and mixed groups affect interpretation. Holm adjustment covered the six Pearson comparisons separately from the six regional pairs. The children correlation had adjusted *p* = 0.0412 despite its small magnitude.

**Two distinct questions.** Coding smoker as one and non-smoker as zero gives a point-biserial correlation of 0.00375 with BMI. The mean BMI difference was 0.0566 kg/m², with Welch *p* = 0.894. Yet BMI–charge correlations were 0.8065 among smokers and 0.0841 among non-smokers. Similar average BMI can coexist with very different relationships between BMI and charges.

## 5. Why qualify the regional conclusion?

**In simple terms** — “The four averages differed in the file. How strongly that supports a wider difference depends on how we treat variation within each region.”

| Step | Result | Interpretation |
|---|---|---|
| Original one-way ANOVA | F(3, 1333) = 2.9261, *p* = 0.0328 | Compares variation between four group means with variation within groups, assuming equal population variances. |
| Brown–Forsythe check | *p* = 0.000869 | The median-centred Levene test compares absolute deviations from each group’s median. The evidence challenges equal spread. |
| Welch ANOVA | F(3, 740.42) = 2.5662, *p* = 0.0535 | Allows unequal variances and adjusts the weighting and degrees of freedom. |
| Effect sizes | η² = 0.00654 and ω² = 0.00430 | About 0.65% of the observed variation lies between regional means. Omega squared adjusts for residual variation and degrees of freedom. |
| Six exploratory Welch comparisons | Smallest Holm-adjusted *p* = 0.0862 | Southeast versus Southwest had the largest gap, $2,388.47. Its unadjusted *p* was 0.0144. No pair cleared the adjusted threshold. |

ANOVA tests the joint null that all four means are equal. It cannot identify a particular pair by itself. Holm compares ordered p-values against progressively less stringent thresholds to control the chance of one or more false positives in a family. No project-wide correction or preregistration is claimed.

Both omnibus p-values lie close to 0.05. Unequal spread provides a substantive reason for the sensitivity check. Report both results, the small share of variation and the possibility of differences in case mix. Failure to reject equality cannot establish equivalence.

## 6. What does regression add?

**In simple terms** — “The first model assumed the same BMI relationship for everyone. The follow-up let it differ by smoking status. That changed how I’d describe the average.”

**Original ordinary least squares (OLS).** The model minimised squared residuals using age, BMI, children, smoking, recorded sex and three region indicators, plus an intercept. Reference categories were non-smoker, female and Northeast. A slope describes the fitted difference in mean charge for a one-unit difference in a predictor, holding the other included characteristics fixed. The intercept extrapolates to zero age and BMI and has little practical meaning.

The full-sample fit had R² = 0.75075 and adjusted R² = 0.74925. The overall F-test assessed all eight slopes jointly. These are explanatory fit statistics. The later predictive linear comparison trained on 1,069 rows and scored 268 separate rows. Its R² of 0.8069 answers a different question.

### What the diagnostic checks found

| Check | Evidence and implication |
|---|---|
| Residual variation | Residual = observed minus fitted charge. The studentised Breusch–Pagan test (Koenker version) gave *p* ≈ 1.57 × 10⁻²². Error spread varied. HC3 uses leverage-adjusted residuals to revise the uncertainty around coefficients. |
| Normality and ordering | A Q–Q plot compares ordered residuals with theoretical quantiles. Jarque–Bera and D’Agostino–Pearson assess departures from normality. Residuals were skewed. Durbin–Watson checks adjacent residuals, but CSV order has no established time meaning. |
| Predictor overlap | Variance inflation factors ranged from 1.004 to 1.652. There was little evidence of severe linear redundancy. The unscaled condition number also depends on units and the intercept. |
| Influence and model form | Cook’s distance flagged 85 records above 4/n for review. None was removed. Twenty negative fitted charges illustrate a limitation of an unrestricted linear model. |

The original common BMI slope was $339.25 per unit. Its conventional 95% interval was $283.12 to $395.38. HC3 widened this to $276.70 to $401.80 without changing the slope. Robust standard errors cannot fix an omitted variable or an unsuitable functional form.

### Follow-up interaction

The review centred BMI at 30 and added smoking status multiplied by centred BMI. Centring makes the smoking coefficient a comparison at BMI 30. It imposes no clinical cut-off. For smokers, the BMI slope is the sum of the BMI and interaction coefficients. Its interval includes their covariance.

| Adjusted association per BMI unit | Estimate | HC3 95% interval |
|---|---:|---:|
| Non-smokers | $23.58 | −$20.74 to $67.89 |
| Smokers | $1,466.65 | $1,347.42 to $1,585.87 |
| Difference in slopes | $1,443.07 | $1,318.91 to $1,567.23 |

The joint HC3 F-test of the regional indicators gave *p* = 0.1040 in the additive model and *p* = 0.00398 with the interaction. These conditional comparisons depend on the model specification. They address a different question from the unadjusted regional ANOVA. The interaction is exploratory and does not establish the effect of weight change.

## 7. Three definitions to give without jargon

- **P-value.** “Assuming the null hypothesis and the test assumptions, how likely would we be to see a result at least this extreme?” It cannot give the probability that a claim is true.
- **95% confidence interval.** “This gives a range of plausible values for the group difference under our assumptions.” Across repeated comparable samples, the method aims to cover the true difference 95% of the time. It does not include 95% of individual charges.
- **Practical importance.** “Would the size of the difference change a decision?” That requires a decision context. The analysis provides no programme costs or observed intervention outcomes.

[Statistical report](../reports/statistical_validation/statistical_validation_report.md) · [Estimates](../reports/statistical_validation/verified_statistics.csv) · [Tests and intervals](../reports/statistical_validation/statistical_test_results.csv) · [Prediction and validation methods](machine_learning_explained.md) · [Return to the talk](presentation_outline.md)
