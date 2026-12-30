# Two-minute dashboard walkthrough

**The question to keep in mind**  
Which differences in insurance charges are convincing, and how much can we rely on a prediction for one person?

Use this page as a cue card. The [spoken version](demonstration_script.md) is for rehearsal. Remember the five cues **middle, gap, region, error, decision**.

## Before the interview

1. Start the local five-page version from the repository root. In PowerShell, run `.\.venv\Scripts\python.exe -m streamlit run app/healthcare_app.py`. Keep the terminal running. Use the local address it displays.
2. Visit **Predictive modelling** and **Individual prediction** once so the model loads. Try **Estimate charge** with the fictional defaults. Return to **Data exploration**, select **Reset filters**, then open **Executive overview**. Check for **1,337** records and the v2 label.
3. Open the five linked screenshots below in order in a second local window. Check they are available offline, particularly if your files sync through OneDrive. Share only the dashboard window and practise switching the shared window to the screenshots.
4. Check the figures are legible at the size the panel will see. If the sidebar covers the report, use its chevron to collapse it. Keep your notes off the shared screen.

## The live route

| Time | Open and point to | What to get across |
|---|---|---|
| 0:00–0:20 | [Executive overview](../../reports/dashboard/screenshots/overview.png). Point to **Mean charge**, **Median charge**, then the right-hand tail of the histogram. | “I’d start with the middle record. A few very high charges pull the average up.” Show $9,386 beside $13,279. |
| 0:20–0:38 | [Data exploration](../../reports/dashboard/screenshots/exploration.png). Under **Smoker status**, choose **Yes**. Wait for **274 of 1,337**. | “This group averaged about $32,050. The gap we saw was substantial, but it cannot tell us what one person would save by quitting.” Leave the filter in place. It applies only here. |
| 0:38–1:10 | [Statistical insights](../../reports/dashboard/screenshots/regions.png) → **Regions**. Point to the two rows under the bars, especially **Below 0.05?**. | “We’re back to the full sample. When the test allowed for more variation in some regions, the result moved across the 5% threshold. I’d qualify the finding.” Leave **Technical insight** closed unless asked. |
| 1:10–1:43 | [Predictive modelling](../../reports/dashboard/screenshots/model.png) → **Prediction errors**. Trace the **MAE** column down from linear regression to the forest and boosting. Scroll to the points away from the dashed line. | “On the same test records, my forest reduced the average miss by 39% compared with linear regression. Boosting was only about $7 closer on average.” Point out the large misses. |
| 1:43–2:00 | [Individual prediction](../../reports/dashboard/screenshots/prediction.png). Leave the fictional profile unchanged. Click **Estimate charge** once and point to the disclaimer. | “This is a historical estimate. I’d use the model to explore patterns. I wouldn’t use it to quote a price.” Stop here. |

## If the panel takes the lead

- **One short interruption** — Answer in one sentence, then resume at the next decision. Drop the live filter if you have already discussed smoking.
- **At 1:10** — Move to the model table even if you have to leave the regional chart on screen only briefly. Keep the point about uncertainty.
- **At 1:43** — If you are behind, stay on the error chart and give the closing line. The individual example is optional.
- **Only 30 seconds left** — Use the [short close](demonstration_script.md#thirty-second-close) without changing pages.

For follow-up, use the [panel questions](likely_panel_questions.md) or [technical and offline fallback notes](technical_fallback_explanations.md).
