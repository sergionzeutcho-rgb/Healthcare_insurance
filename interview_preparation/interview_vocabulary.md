# Interview vocabulary | Explaining the analysis clearly

**Use the everyday sentence first.** Add a technical term if it helps answer the follow-up. These examples use the [five-minute presentation](presentation_outline.md) and the reviewed dashboard. Pick wording that sounds like you.

## Describe the data

| Term | Meaning | A sentence you can use |
|---|---|---|
| Unit of analysis | What one observation represents | “I analysed individual records. Without identifiers, I can’t verify that every record represents a different person.” |
| Provenance | Where the data came from and how they changed | “The project cites Kaggle. The checks use the exact CSV preserved in the repository.” |
| Denominator | The group behind a percentage | “Of the 1,337 retained records, 274 were marked as smokers. That’s about one in five.” |
| Deduplication | Applying a stated rule to repeated rows | “I kept the first copy of an exact repeat. Matching characteristics alone weren’t grounds for deleting a record.” |
| Data quality assurance | Checks that prevent or identify data problems | “The later checks compare the source fields, row order and output counts with the historical files.” |
| Reproducibility | Getting consistent results from the same data and method | “Another analyst can rerun the checks without overwriting the original evidence.” |
| Representativeness | How closely the sample reflects the target population | “The sampling method is unknown, so I’d be cautious about applying these averages elsewhere.” |

## Talk through a chart

| Term | Meaning | A sentence you can use |
|---|---|---|
| Distribution | How observations are spread across values | “Most charges sit towards the left of the chart. A small number extend much further to the right.” |
| Histogram | Counts in consecutive numeric intervals | “Each bar counts records in a $2,500 band. A higher bar means more records in that range.” |
| Right skew | A distribution with a longer upper tail | “High charges pull the mean above the median, which is why I show both.” |
| Median and interquartile range | The middle value and the width of the middle half | “Half the charges fell between about $4,750 and $16,660. The middle charge was about $9,400.” |
| Box plot | A display of the median, middle half and more distant observations | “The line marks the median. A point beyond a whisker is a reason to investigate the record.” |
| Scale and baseline | How chart position or length encodes a value | “I started the bars at zero so their lengths give a fair comparison of the averages.” |
| Scatter plot | Paired measurements shown as points | “Each dot is a record. The separate symbols help us see how the BMI pattern differs by smoking status.” |
| Filter scope | Which results a selection changes | “The filter changes the chart, figures and download together. The formal tests still use all 1,337 records.” |

## Explain uncertainty

| Term | Meaning | A sentence you can use |
|---|---|---|
| Association | Two measures vary together | “Smoking status was associated with higher charges. These data don’t tell us what would happen after quitting.” |
| Confounding | Another factor could help explain the observed relationship | “The mix of people may differ by region. I’d check that before attributing the gap to location.” |
| Interaction | A relationship differs by group or by another variable | “The relationship between BMI and charges was much steeper among smokers.” |
| Effect size | Magnitude of an observed difference or association | “The mean gap was about $23,600. That tells us how large the difference was.” |
| Standard deviation | Spread of observations within a group | “Individual charges varied more among smokers.” |
| Standard error | Estimated sampling variability of an estimate | “The standard error tells me how much a sample mean or difference might vary across comparable samples.” |
| Confidence interval | Range from a method designed to have a stated coverage rate | “Under the assumptions, the evidence is consistent with an average gap of roughly $22,200 to $25,000.” |
| Statistical significance | A test result crossed the chosen threshold under its assumptions | “The original test met the 5% threshold. The check allowing unequal spread just missed it.” |
| Practical significance | Whether the magnitude matters for a decision | “Even a detectable difference may be too small to justify changing how we work.” |
| Sensitivity analysis | Varying a defensible assumption or method to check the conclusion | “I’d put both regional results on screen so the panel can see how the assumption affects my advice.” |
| Multiple comparisons | More tests create more opportunities to flag a difference by chance | “After allowing for all six regional comparisons, no individual pair met the threshold.” |

## Discuss prediction and risk

| Term | Meaning | A sentence you can use |
|---|---|---|
| Baseline model | A simple reference for comparison | “How much do we gain over giving everyone the same estimate?” |
| Holdout | Records set aside before training | “The original model was tested on 268 records excluded from fitting.” |
| Cross-validation | Repeated evaluation on different parts of the same dataset | “Each record took a turn in a test group. That showed how much the score depended on the split.” |
| Leakage | Using information in training that would be unavailable at prediction time | “The charge was kept out of the inputs, and category encoding was fitted on training records.” |
| Residual | Actual charge minus predicted charge | “A positive residual means the model estimated too little.” |
| MAE | Average absolute error | “The forest missed by about $2,550 on average, in either direction.” |
| RMSE | Error measure giving greater weight to large misses | “This score rises more sharply when a few predictions are far out.” |
| R² | Squared-error performance relative to the evaluation mean | “The forest captured about 88% of the variation in test charges. Individual estimates could still be far out.” |
| Permutation importance | How performance changes after shuffling one field | “Mixing up smoking status made predictions much worse, showing how heavily the model relied on it.” |
| External validation | Testing on independent data relevant to the intended use | “I’d need a separate sample before concluding that the model works elsewhere.” |

## Phrases for difficult moments

- **A statistician asks for precision.** “The short answer is that the regional result was sensitive to the spread within groups. I can show you the two test results.”
- **A manager asks what to do.** “I’d investigate the case mix before acting on the difference between offices.”
- **You need to correct yourself.** “Let me correct the denominator. That figure refers to the 268 test records.”
- **You cannot recall a decimal.** “I can give you the rounded result and show you where the exact figure is recorded.”
- **You have no evidence for a claim.** “I didn’t test that. To answer it, I’d need to follow comparable cases over time.”
- **The panel wants a decision.** “I’d use this for exploration. The size of the individual errors would stop me using it to set a price.”

**Pronunciation for rehearsal** — Say “R squared”, “mean absolute error”, “root mean squared error” and “Welch’s analysis of variance” on first use. Say 0.0328 as “zero point zero three two eight”. When time is short, “just below five per cent” works for the original regional p-value, provided the exact values are visible.

[Practise panel questions](technical_questions.md) · [Statistical explanations](statistical_methodology.md) · [Model explanations](machine_learning_explained.md)
