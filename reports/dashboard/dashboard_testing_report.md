# Dashboard testing report

**Phase 5 · Local validation on 30 December 2026**

All 27 automated tests passed. Seven cover the dashboard and 20 cover existing ETL and model validation. Separate local browser checks exercised the live Streamlit process on the loopback address. No remote application was accessed for testing or updated.

## Reproduce the automated checks

Run these commands separately from the repository root using the project environment.

```sh
python -B -X utf8 -m unittest discover -s tests -v
python -m streamlit run app/healthcare_app.py --server.headless true --server.address 127.0.0.1 --server.port 8573 --browser.gatherUsageStats false
```

The second command starts the local app at `http://127.0.0.1:8573/`. The tests use Python 3.12.8, NumPy 1.26.1, pandas 2.1.1, Plotly 5.17.0, Streamlit 1.40.2 and scikit-learn 1.3.1. Streamlit emitted its bare-mode context warning during AppTest setup. No app exception or error was reported in the tested views.

### Automated evidence

| Check in [test_dashboard_smoke.py](../../tests/test_dashboard_smoke.py) | Observed result |
|---|---|
| Source and six headline figures | 1,337 retained rows, nine matching columns, exactly five BMI boundary changes. Mean $13,279, median $9,386, mean age 39.2 years, mean BMI 30.7 kg/m², smoking prevalence 20.5%. |
| Combined filters and CSV | A six-filter selection matched an independent query. Reading the exported bytes back reproduced the same rows, fields and values. |
| Chart data | Age, BMI and charge bin counts reconciled to the sample. The stacked series contained 274 smokers and 1,063 non-smokers. The group chart used the calculated means and a zero baseline. |
| Original model | Verified the model fingerprint, held-out scores, residual sign, default estimate and alternate profile. A deliberately incorrect reference R² triggered the expected rejection. |
| Startup and filter states | AppTest started the overview. Selecting smokers showed a $32,050 mean and 100% prevalence. An empty age and BMI combination hid charts and download. Reset restored all ten columns and 1,337 records. |
| Statistical and model views | Checked the smoking interval, both regional results, model table and plots, error distribution, three subgroup views, small-group warning, feature importance and fold table. |
| Prediction | The disclaimer appeared before submission. The default fictional profile gave $5,173 rounded. Changing the smoking input cleared the previous result and recalculation produced a different estimate. |

**Technical insight**  
AppTest executes the Streamlit script and inspects its elements and state. Data and Plotly tests check the values fed into the interface. The checks also cover the original saved estimator on the reconstructed test split. The archived results are internal comparisons on this dataset.

**In simple terms**  
The figures, filters and download agree. Changing the inputs clears an old prediction. Reproducing a historical score cannot establish how well the model would perform on new customers.

### Local browser checks

Playwright drove headless Chromium against the local server. These were session checks, separate from the committed Python tests. The following steps can be repeated manually.

1. Open [Executive overview](screenshots/overview.png). Check the six figures and both plots. Review the smaller [tablet](screenshots/overview-768.png) and [phone](screenshots/overview-390.png) layouts. The main page had no horizontal overflow at the three tested widths.
2. In [Data exploration](screenshots/exploration.png), select **Yes** under **Smoker status**. Download the CSV. Chromium received 274 data rows, all marked yes. Switch between groups, relationships, age and the data table. Reset filters and check that the download returns to 1,337 records.
3. In **Statistical insights**, inspect smoking, BMI and [Regions](screenshots/regions.png). Expand **Technical insight**. The regional table showed p = 0.0328 and p = 0.0535.
4. In [Predictive modelling](screenshots/model.png), inspect the two diagnostic plots, then **Error distribution**. Browser histogram counts totalled 268. The model comparison download contained 13 result rows across evaluation schemes. Visit subgroups, feature importance and cross-validation.
5. Open [Individual prediction](screenshots/prediction.png), use the fictional defaults and press **Estimate charge**. Open the profile comparison. The displayed estimate, mean, median and difference rendered as currency after correcting a Markdown maths-formatting issue.

### Scope and limitations

- The dashboard source style check reported zero warnings and zero failures. An additional automated visual inspector timed out connecting to Chromium. No result is claimed for that inspector. The screenshots and interactions above came from the separate working Playwright session.
- Browser coverage was local Chromium only. Small-screen checks focused on the overview. No physical-device, assistive-technology, concurrent-load or live-host tests were run.
- SHA-256 comparison against the earlier workspace snapshot found the original raw and cleaned files, notebook, v1 scripts and model, Phase 2 and 3 reports and deployment files unchanged. The dashboard entry point changed as intended. The Phase 4 audit comparison passed during loading.
- Project files from earlier phases are present locally. A checkout needs those scripts and report CSVs alongside this dashboard. No commits, pushes or deployment were performed.
