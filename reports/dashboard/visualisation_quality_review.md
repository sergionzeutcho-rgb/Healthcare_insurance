# Visualisation quality review

## Changes to the original interpretation

The [statistical results](../statistical_validation/statistical_test_results.csv) and [model comparison](../machine_learning_validation/model_comparison.csv) remain unchanged. The local dashboard now applies those findings consistently. The earlier README narrative and the deployed application may still contain historical claims.

| Earlier dashboard | Technical insight | In simple terms |
|---|---|---|
| An average of $13,270 appeared alongside cleaned data. | The raw mean rounds to $13,270. The 1,337 retained records have a mean of $13,279.12. The median rounds to $9,386. | A few large charges pull up the average. The median marks the middle of the records. |
| The non-smoker mean was given as $8,434 and the gap as $23,616. | Consistent cleaned denominators give $8,440.66 for 1,063 non-smokers and $32,050.23 for 274 smokers. Welch’s two-sided test gives a difference of $23,609.57, 95% interval $22,190.79–$25,028.35 and p ≈ 6.26 × 10⁻¹⁰³. | Average charges differed substantially. The size of the gap matters alongside the evidence against equal means. |
| Annual savings and programme returns were projected from group differences. | The data do not establish the charge period, treatment response, programme costs or a causal effect. The comparison is unadjusted. Independence is an assumption. | These records cannot tell us how much someone would save by quitting or what a programme would return. |
| The original BMI regression was translated into a fixed saving per unit lost. | The additive coefficient was $339.25 per BMI unit. An exploratory interaction allows separate adjusted slopes. With HC3 errors, the non-smoker slope is $23.58, 95% interval −$20.74 to $67.89. The smoker slope is $1,466.65, interval $1,347.42 to $1,585.87. | The association was steeper among smokers. A change in one person’s future charge cannot be inferred from comparing different people. |
| The regional result was described as significant with 96.7% confidence. | Classical ANOVA gives p = 0.0328. The Brown–Forsythe variance check gives p = 0.0009. Welch ANOVA allows unequal variances and gives p = 0.0535. The smallest Holm-adjusted pairwise p is 0.0862. A p-value is not the probability that a conclusion is true. | The largest observed gap was about $2,388. Whether the test crossed 5% depended on how it treated differences in spread. The evidence is inconclusive and does not prove equality. |
| R² was labelled 88.4% accuracy and used to imply reliability. | The original forest’s test R² is 0.8843. Its MAE is $2,549.17 and RMSE is $4,610.65. Mean five-fold R² is 0.8386. Of 268 test predictions, 19 missed by over $10,000. | The model captured much of the variation, yet individual estimates could be far off. |
| The original forest was presented without a like-for-like baseline. | Test MAE was $9,861.80 for the training mean, $4,177.05 for linear regression and $2,542.19 for boosting. The paired 95% bootstrap interval for boosting’s MAE gain over the forest runs from −$190.81 to $219.16. | The forest improved substantially on the simple methods. The roughly $7 average advantage for boosting is too uncertain to justify replacing the original predictor on that basis alone. |

## Chart choices

| View | How to read it | Safeguard |
|---|---|---|
| Charge histogram | Bar height counts records in $2,500 bands. Hatching identifies smokers. | Fixed bands retain the upper tail and support repeated selections. Counts reflect unequal group sizes. Compare group means separately. |
| Age and BMI histograms | Five-year age bands and two-unit BMI bands show how common each range is. | The vertical scale starts at zero. Units are years and kg/m². The plotted ranges contain the entire validated sample. |
| Group comparisons | Horizontal bars compare mean charges in USD. Tables give counts and medians. | Zero baselines, direct amounts and category labels prevent an exaggerated gap. Region labels support four broad group comparisons without implying precise geographic coverage. |
| Relationships | Points show recorded charges against age or BMI. Shape and colour distinguish smoking groups. | The correlation table gives exact rounded coefficients in place of a redundant colour scale. A dash flags an undefined result. Overlapping points can conceal density. |
| Smoking comparison | A box shows the middle half of recorded charges. The centre line is the median. | Distant observations are retained. The interval above the chart refers to the mean difference, separate from the spread of individual charges. |
| Model diagnostics | The equality line compares actual and predicted charges. The residual chart uses a zero reference and symmetric limits. A separate histogram counts residuals in $2,000 bands. | Residual means actual minus predicted. A positive value indicates an underestimate. These displays address error magnitude and direction directly. The original normal quantile plot was omitted because the forest does not require normally distributed errors. |
| Model and subgroup tables | Aligned values make models, fold results and group sizes directly comparable. | Highlighting identifies the original forest. Group R² depends on variation within each group. Small groups are flagged. Permutation importance measures reliance on each original field, without assigning causal effects. |

Amounts are rounded to whole US dollars on screen. Differences use full precision before rounding, so subtracting rounded labels can differ by one dollar. The exploration export retains the underlying values.

## Layout and accessibility review

The design uses the Achromatic Ledger direction, seed 1128699214, with a restrained blue accent, slate comparisons and tabular figures. Native Streamlit controls and locally available typography keep the report usable without a separate font service. The interface uses plain-language summaries, expandable methods, direct labels and consistent section order.

- [Desktop at 1,440 px](screenshots/overview.png) fits six figures on one line and pairs the distribution with the group comparison. Shorter laptops require vertical scrolling for the supporting findings.
- [Tablet at 768 px](screenshots/overview-768.png) uses three figures per row and stacks the charts. Streamlit can overlay the sidebar at this width. Collapse it with the chevron to read the report.
- [Phone at 390 px](screenshots/overview-390.png) uses two figures per row. The comparison follows the distribution vertically. Wide tables can scroll within their own area. The fixed header has a solid background to keep navigation legible while scrolling.

The app uses chart titles outside the plots, explicit axis units, secondary encodings and supporting text. Dense scatter plots still benefit from a larger screen. The review did not certify screen-reader behaviour, every zoom setting or compliance with an accessibility standard.
