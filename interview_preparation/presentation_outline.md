# Five-minute presentation | What can insurance charges tell us?

**UK Insolvency Service · HEO Data Analyst interview**

The panel should leave with one judgement. The strongest group difference was clear, the regional evidence was sensitive to assumptions, and even a useful model could make a large individual error.

Use the bold cues to speak in your own words. The quotations are rehearsal wording. All figures are in US dollars. Aim to finish at **4:45**, leaving 15 seconds for a pause or a screen change.

| Time | Cue | Show |
|---|---|---|
| 0:00–0:35 | **Question and ownership** | [Executive overview](../reports/dashboard/screenshots/overview.png) |
| 0:35–1:20 | **Check the records** | Stay on the overview. Point to the median and the long tail of the histogram. |
| 1:20–2:00 | **Size of the difference** | Compare the two bars and their group counts. |
| 2:00–3:00 | **A conclusion I qualified** | [Regional tests](../reports/dashboard/screenshots/regions.png). Point to the two rows below the chart. |
| 3:00–4:05 | **Prediction and the cost of errors** | [Model comparison](../reports/dashboard/screenshots/model.png). Follow the MAE column, then point to the dots far from the diagonal. |
| 4:05–4:45 | **Recommendation and public service** | Leave the error chart visible and address the panel. |

## Rehearsal wording

### 0:00–0:35 · Question and ownership

> “The average insurance charge was about thirteen thousand dollars. How well does that describe a typical case? That question shaped my healthcare analytics project.
>
> I prepared the data, tested the patterns, trained a model and built and deployed the original dashboard. AI tools helped with development. I made the analytical decisions.”

### 0:35–1:20 · Check the records

> “I started with 1,338 records. There were no missing values and one row appeared twice. I kept the first occurrence. Without a unique identifier I can count records, but I can’t confirm how many different people they represent.
>
> Look at the right of this chart. A few large charges pull the average up. The middle charge was about $9,400. I showed both measures because planning total expenditure and describing a typical case are different questions.”

### 1:20–2:00 · Size of the difference

> “Smoking status showed the clearest difference. Average charges were about $32,000 for smokers and $8,400 for non-smokers. Charges were also much more spread out in the smoker group, so I used Welch’s test, which allows for that.
>
> The difference was substantial. But these records compare different groups. We didn’t observe the same individuals before and after quitting, so I couldn’t promise a saving of that size.”

### 2:00–3:00 · A conclusion I qualified

> “Here’s a finding I’d qualify. My original analysis found a statistically significant difference across four regions. The highest and lowest averages were about $2,400 apart.
>
> During interview preparation, I requested a further AI-assisted review. It reproduced my original result and checked an assumption behind it. Charges varied much more within some regions than others.
>
> The second row shows what happened when Welch’s test allowed for that. The result moved just outside the usual 5% threshold. I’d report both results. Before recommending different treatment by region, I’d investigate whether the mix of cases differed.”

### 3:00–4:05 · Prediction and the cost of errors

> “Could I estimate a charge using six recorded characteristics? I set aside a fifth of the records for testing and trained a Random Forest. It averages predictions from many decision trees.
>
> The later review compared models on those same records. This column shows the average size of a mistake. Linear regression missed by about $4,180. My forest missed by about $2,550, a reduction of 39%.
>
> But look at the points away from the line. The forest missed by more than $10,000 in 19 cases. Linear regression did that in 16. Before recommending a model, I’d ask which mistakes mattered most.”

### 4:05–4:45 · Recommendation and public service

> “The dashboard shows where individual estimates can go wrong. I’d use it to investigate patterns. I wouldn’t use it to set an insurance price.
>
> At the Insolvency Service, suppose I were comparing case completion times across offices. I’d agree when a case starts and ends, check how open cases are handled and compare the mix of cases before advising whether a difference justified action.”

## If you want to demonstrate the application live

Use **one** of these formats. The five-minute route above already includes visual evidence.

- **Five minutes with a live demo.** Use the opening and data checks until 1:20. Introduce the later AI-assisted review, then use the [two-minute walkthrough](dashboard_demonstration/two_minute_walkthrough.md) from 1:30 to 3:30 **in place of** the three findings sections. At 3:30, explain the 19 versus 16 large misses, then give the public-service close. Avoid repeating the individual pricing caveat.
- **Five minutes with questions afterwards.** Use the three screenshots in the table. Keep the app ready for a panel request. The [offline recovery notes](dashboard_demonstration/technical_fallback_explanations.md) cover a failed connection or app.

**If interrupted at four minutes**, answer briefly and close with “The regional result depended on an assumption, and the model with the lower average error still made some large mistakes. I’d make those limits visible before anyone acted on the figures.”

## Final rehearsal

1. Read the cues once. Then practise with just the three pictures and a timer. Check the clock at **2:00** and **4:05**.
2. If running long, drop the exact group means and say “about $23,600 apart”. Keep the regional check and the recommendation.
3. For a technical interruption, give the answer first and offer the calculation. The regional p-values are **0.0328** and **0.0535**. The forest’s test R² is **0.8843** and its five-fold mean is **0.8386**.
4. Keep attribution precise. The comparisons, sensitivity checks and revised local dashboard came after the original capstone. Only describe review work you personally performed or checked as your own.

[Statistical methods](statistical_methodology.md) · [Model guide](machine_learning_explained.md) · [Panel questions](technical_questions.md) · [Project defence](project_defence.md) · [Vocabulary](interview_vocabulary.md)
