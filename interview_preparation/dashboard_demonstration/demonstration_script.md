# Demonstration script

Use your own words around the lines in quotation marks. The italic directions are silent. All amounts are US dollars. Rehearse once with a timer, including the clicks. Aim to reach the model table by 1:10.

## 0:00–0:20 · What does a typical charge look like?

*Start on Executive overview. Move from the median to the long tail of the histogram.*

> “I built this dashboard to explore insurance charges. The middle charge was about $9,400. A few very high charges pulled the average above $13,000.”

## 0:20–0:38 · What changes when I filter?

*Open Data exploration. Choose Yes under Smoker status. Pause for the count.*

> “For these 274 smokers, average charges were about $23,600 higher than for non-smokers. That gap can’t tell us what someone would save by quitting.”

## 0:38–1:10 · What made me qualify a finding?

*Open Statistical insights and select Regions. Point to the two test results in turn.*

> “Back on the full sample, here’s a finding I’d qualify. My original comparison of four regional averages met the usual 5% threshold for statistical significance.”

*Pause at the Welch ANOVA row.*

> “Charges varied more within some regions. Welch’s ANOVA allowed for that, and the result fell just outside the threshold. I’d describe the regional evidence as inconclusive.”

## 1:10–1:43 · How much did the model help?

*Open Predictive modelling. Point to MAE, then scroll to the prediction errors.*

> “I trained a Random Forest. The follow-up review compared models on the same test records. This column shows the average size of each model’s mistakes.”
>
> “The forest cut that error by 39% against linear regression. Gradient Boosting was just seven dollars closer on average. The forest still missed by over $10,000 in 19 cases.”

## 1:43–2:00 · Where would I draw the line?

*Open Individual prediction. Click Estimate charge using the fictional defaults. Pause at the result.*

> “That figure looks precise. We haven’t tested the model on another population, so I’d use it to explore patterns. I wouldn’t offer a quote.”

## Thirty-second close

*If interrupted, keep the current screen visible and use this instead of the remaining script.*

> “Two checks shaped my judgement. The regional finding depended on how the test handled differences in spread. And although my Random Forest cut average error by 39% against linear regression, some estimates were over $10,000 out. I’d report those limits alongside the headline findings so a decision-maker knows how far to rely on them.”

## If the chair asks why this matters to the Insolvency Service

> “I’d take the same approach to comparing caseloads across offices. I’d check that each office counted cases in the same way, look at differences in case mix and explain how much confidence to place in any apparent gap.”

This is an example of how you would approach a new question. The project used healthcare data throughout. See the [cue card](two_minute_walkthrough.md) for the screen sequence.
