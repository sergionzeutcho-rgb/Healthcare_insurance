# Likely panel questions

**Answer the question first.** Give the short answer, then pause. If the panel wants the method, use the [technical notes](technical_fallback_explanations.md). If the chair invites you to continue, pick up at the next finding rather than replaying the previous screen.

## Executive overview and data exploration

### 1. What did you personally do, and where did AI help?

“I carried out the original cleaning, analysis and testing, trained the forest, and built and deployed the original dashboard. I used AI for development assistance and took responsibility for the decisions. The sensitivity checks, model comparisons and local dashboard revision came later, during an AI-assisted review.”

### 2. Why show both the mean and median?

“The median tells me where the middle record sits. The mean also reflects the size of the largest charges. Showing both helps explain why a single headline average can give a misleading impression of a typical record.”

*Point to the long right-hand tail. Resume with the smoker filter.*

### 3. How confident are you that these are 1,337 different people?

“I can confirm 1,337 retained records. One exact repeat was removed from 1,338 rows. Without a unique identifier, I can’t confirm that every row represents a different person.”

### 4. Why do some figures differ from the original dashboard?

“Some original labels used averages from the raw file. The cleaned non-smoker average is $8,440.66, compared with $8,434.27 before removing the repeated row. The later BMI correction changed five category labels only. It left charges and model inputs unchanged.”

### 5. Can you show me a smaller group?

“Yes. I’ll keep the smoker filter and select a region. The count, chart and export now refer to the same selection. I’d check the group size before interpreting the average.”

*Read the displayed count. If there are no matches, use **Show all records**. Return to **Statistical insights** and say, “The formal tests use the full sample.”*

### 6. Does smoking explain the whole difference?

“The difference is between groups who may differ in other ways. We have no follow-up showing how an individual’s charges changed after quitting. I couldn’t promise that saving.”

## Statistical insights

### 7. Did you switch tests because you disliked the regional result?

“No. The original comparison assumes equal variation across regions. The data gave evidence against that assumption. The review kept both results visible so you can see how much the conclusion depends on it.”

### 8. Does a p-value of 0.0535 mean the regions are the same?

“No. The data give limited evidence of a difference once the unequal spread is allowed for. The two p-values are close to the cut-off. I wouldn’t make a regional decision on that distinction alone.”

### 9. Which region should we prioritise?

“The Southeast had the highest observed average. None of the six regional pairs met the threshold after allowing for multiple comparisons. I’d investigate case mix, sample coverage and the decision we’re trying to make before recommending priorities.”

*If time is short, move to **Predictive modelling** with “I also checked whether extra complexity improved prediction.”*

### 10. What about BMI?

“The association between BMI and charges looked much steeper among smokers. A follow-up regression allowed the relationship to differ by smoking group. For non-smokers the interval included zero, so the direction was less clear.”

*If requested, select **BMI and smoking**. The dots are recorded values. The table gives estimates after accounting for other recorded characteristics.*

## Predictive modelling and individual prediction

### 11. Why choose a Random Forest over linear regression?

“A forest can capture patterns that bend or differ between groups. In the later comparison its average error was about $1,628 lower on the same test cases. That’s an improvement in prediction, with no demonstrated financial saving.”

### 12. Gradient Boosting scored better. Why keep the forest?

“Boosting had the lowest average error and a better score when large misses counted more. Its average advantage was about $7, with uncertainty covering either model winning. I kept the original predictor for continuity. I’d test boosting further if large errors were especially costly.”

### 13. Does 0.8843 mean 88% of predictions were correct?

“No. It measures how well the model captured differences in charges across these test records. For an individual, I’d look at the size of the misses. Nineteen predictions were more than $10,000 out.”

### 14. Did the forest reduce every kind of error?

“No. It reduced average error compared with linear regression, but it had 19 misses above $10,000 against 16 for linear regression. If that threshold mattered operationally, I’d evaluate it directly.”

*The counts are in the [model comparison CSV](../../reports/machine_learning_validation/model_comparison.csv), in the holdout rows under `abs_over_10000`.*

### 15. Would you use it to set a price or make a decision about someone?

“No. We don’t know how representative these records are. The errors vary across groups and we have no independent population test. I’d need evidence on performance, fairness and appropriate use before considering an operational application.”

### 16. What decision did the project actually change?

“It changed how I’d present the regional evidence and the limits I’d put on the model. I can demonstrate those analytical decisions. I have no evidence of realised savings or a policy change.”

## If the question goes beyond the evidence

“I haven’t tested that. I’d first agree what outcome matters, then check it against an appropriate comparison.” If the panel gives you a specific scenario, name the extra data or test that would answer it.

If time has run out, use the [short close](demonstration_script.md#thirty-second-close).
