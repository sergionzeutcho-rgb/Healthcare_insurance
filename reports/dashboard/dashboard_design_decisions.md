# Dashboard design decisions

## What to show the interview panel

Start with the [executive overview](screenshots/overview.png). The mean recorded charge was $13,279 and the median was $9,386. The histogram shows why those numbers differ. Then open [Regions](screenshots/regions.png) and expand **Technical insight** to show how checking an assumption changed the interpretation. Finish with the [prediction errors](screenshots/model.png) to show what the model can and cannot do.

This is the local Phase 5 revision of the existing Streamlit app. The original notebook, trained model and validation reports remain the evidence for the earlier work. The live application was left alone. The earlier dashboard source is available at `0076e41:app/healthcare_app.py`.

| Question | Page and scope | Decision |
|---|---|---|
| What is typical and what stands out? | [Executive overview](screenshots/overview.png), all 1,337 records | Show six figures together. Place the charge distribution beside the smoking group comparison. |
| Does the pattern hold in a selection? | [Data exploration](screenshots/exploration.png), selected v2 records | Combine the former data overview and exploration pages. Keep the data table, quality summary, six filters, relationships and CSV download together. |
| How strong is the evidence? | [Statistical insights](screenshots/regions.png), full sample | Show the estimated size of the difference, uncertainty and assumptions. Keep the original regional test alongside the sensitivity check. |
| How well does prediction work? | [Predictive modelling](screenshots/model.png), Phase 3 evaluation | Compare four methods, then inspect the original forest’s errors, groups, reliance on inputs and five-fold results. |
| What does an estimate mean? | [Individual prediction](screenshots/prediction.png), hypothetical inputs | Retain the six-input v1 predictor, alternate profile and comparable examples. Explain the risk of individual error before interpreting the number. |

Every major section leads with **In simple terms**, split into how to read it, what it shows and what to be careful about. Each page closes with **Questions you may have**. **Technical insight** expands to show the method, assumptions or limits. This lets the presenter answer a methodological question without losing the main message.

## Data handover

**Technical insight**  
[Phase 4 ETL](../../src/v2/etl.py) prepares v2 in memory from the bundled raw CSV. The app requires the generated audit to match the [saved checks](../data_quality/data_validation_results.csv). Of 1,338 input rows, one repeated row was removed. Nine of ten output columns match v1 in order, including all six model inputs and charges. The only changes are five BMI labels at 18.5, 25 and 30. Each threshold belongs to the band starting at that value. Phase 3 already used these lower-inclusive BMI bands for subgroup evaluation.

**In simple terms**  
The same people and charges are being compared. Five records now appear in the correct BMI band. The original model uses the BMI number, so the corrected labels do not change its predictions. Identical records cannot be confirmed as the same person without an identifier.

## What filters change

**Technical insight**  
The same selection feeds counts, means, medians, smoking prevalence, distributions, group tables, correlations and the ten-column CSV. Age and BMI bounds are inclusive. Categorical filters combine with the ranges using AND. A selection below 30 receives a caution, a display convention rather than a statistical threshold. An empty selection offers a reset and suppresses charts and downloads. A constant variable has no defined Pearson correlation and displays a dash.

**In simple terms**  
Choose **Smoker status → Yes** to see 274 records. Downloading the CSV gives those same records. Clear the filters to return to 1,337. Filters only affect exploration. The tests and model results keep the samples on which they were calculated.

## Evidence and prediction

**Technical insight**  
The [Phase 2 results](../statistical_validation/statistical_test_results.csv) provide the tests and intervals. The [Phase 3 tables](../machine_learning_validation/machine_learning_validation_report.md) provide comparison, subgroup, permutation and fold results. The model comparison download includes the underlying evaluation schemes, including training-only checks. The displayed test columns use 268 held-out cases. The five-fold column averages fold scores on the full cohort. Subgroup results pool the five sets of out-of-fold predictions. These answer different questions.

The app checks the v1 model file against the stored SHA-256 digest before loading it. For diagnostics it reconstructs the original 80/20 split with seed 42. It checks the sample size, R², MAE, RMSE and maximum absolute error against the saved model row before plotting. No estimator is fitted in the app.

**In simple terms**  
The dashboard reuses the reviewed work. It checks that the original forest still produces the expected results. No new customers or external insurance records were available for testing. The prediction is a demonstration using fictional details. Examples match only smoking status and age within five years, in file order. They do not provide a personal range of likely costs.

## Running and maintaining the app

From the repository root in an environment with `requirements.txt` installed, run

```sh
python -m streamlit run app/healthcare_app.py
```

Keep the original data, model, v2 scripts and Phase 2–4 report CSVs together. No v2 export is required. For a new checkout, include these earlier-phase files in version control. The local workspace contains files from earlier phases that have yet to be committed.

- [healthcare_app.py](../../app/healthcare_app.py) handles the pages, widgets, explanations and caching.
- [analysis.py](../../app/analysis.py) loads and verifies inputs, selects rows, calculates summaries and obtains model predictions.
- [charts.py](../../app/charts.py) builds Plotly figures. [dashboard.css](../../app/dashboard.css) and [the Streamlit theme](../../.streamlit/config.toml) control presentation.

Streamlit caches prepared data, report tables and holdout diagnostics. It shares the read-only model resource across reruns. File modification times form part of the cache keys. Missing evidence or a failed input check produces a warning instead of fallback figures. Restart Streamlit after replacing code or restoring files with preserved timestamps. The app trusts the archived report contents, so changes to them require independent review.

See the [visual review](visualisation_quality_review.md) for corrections and the [test record](dashboard_testing_report.md) for evidence and limits.
