# Data quality assessment

**Healthcare Insurance · Phase 4 · 30 December 2026 · Original commit `0076e41`**

[Recorded checks](data_validation_results.csv) · [Reproduction instructions](etl_methodology.md) · [New ETL](../../src/v2/etl.py) · [Original ETL](../../src/v1/etl.py)

## Decision for the analyst

The revised process retained **1,337 of 1,338 source records** after removing one full-row repeat. It reproduced all seven original fields in the original retained order, plus the existing age and parent indicators. **Only five BMI labels changed.** The statistical and predictive analyses used continuous BMI. No changes to those results, the historical dataset or the dashboard were necessary.

This confirms consistency with the supplied files. It does not prove that the source is representative, that every submitted value is true or that each retained record represents a different person.

| Measure | Raw snapshot | Archived v1 | Phase 4 reconstruction |
|---|---:|---:|---:|
| Records | 1,338 | 1,337 | 1,337 |
| Fields | 7 | 10 | 10 |
| Missing cells | 0 | 0 | 0 |
| Repeated rows beyond the first | 1 | 0 | 0 |
| Records outside the historical numeric ranges | 0 | 0 | 0 |

The [aggregate evidence](data_validation_results.csv) contains 21 passing checks, 13 information rows and no review flags. Counts, fingerprints and recorded transformations have separate meanings. For example, one duplicate removed is an observed event, not a failed output check.

## Review of the original transformations

| Decision | Technical explanation | Plain English |
|---|---|---|
| Keep CSV extraction, tighten input checks | v1 relied on pandas inference and the working directory. v2 uses a repository-relative default, explicit UTF-8 parsing, unique named columns and a seven-field check on each record. | A misplaced field, missing column or broken file now stops the run before it can affect the analysis. |
| Keep standardisation | Remove surrounding spaces and lowercase category codes before matching to the project vocabulary. The bundled source needed zero category edits. | Different capitalisation and extra spaces no longer make identical categories look different. |
| Change missing-value handling | v1 string conversion can hide nulls, and later coercion plus row deletion can discard malformed values. v2 preserves nulls and rejects an incomplete input before export. | The analyst is told which field needs attention. No missing value is guessed and no incomplete record silently disappears. |
| Keep numeric conversion with explicit checks | Age and children must be integral. BMI and charges use finite floating-point values. Domain errors halt processing. Exceptions to narrower historical ranges are reported separately. | An invalid number stops the run. A valid but unusual amount stays visible for review. |
| Keep complete-row deduplication and change its order | v1 deduplicated before standardising. v2 normalises all seven fields first, then keeps the first occurrence in input order. One exact repeat and no additional normalisation-only repeats occurred in this snapshot. | The same record entered with different formatting is counted once. Two similar profiles with different charges are kept. |
| Retain age bands and parent flag | The age rule remains right-inclusive. The integer parent flag equals one when recorded children exceed zero. Both columns match v1 exactly. | These fields support summaries. The parent flag is a shorthand for the recorded child count, not proof of family circumstances. |
| Correct BMI boundary membership | The v1 code used right-inclusive bins while its comments specified lower-inclusive thresholds. v2 assigns the boundary to the higher band. | A BMI of exactly 25 now falls into the band beginning at 25. The original measurement is unchanged. |
| Keep explicit export and add verification | v1 wrote directly to the historical file. v2 validates in memory, re-parses its CSV and only exports to an absent directory on request. | A routine check cannot replace the original data. An analyst gets separate files for a new run. |

## What changed at BMI boundaries

| BMI value | v1 label | v2 label | Affected |
|---:|---|---|---:|
| 18.5 | underweight | normal | 1 |
| 25 | normal | overweight | 2 |
| 30 | overweight | obese | 2 |

| Historical category name | v1 records | v2 records | Net change |
|---|---:|---:|---:|
| underweight | 21 | 20 | −1 |
| normal | 226 | 225 | −1 |
| overweight | 386 | 386 | 0 |
| obese | 704 | 706 | +2 |

**Technical explanation.** The comparison checks individual row positions. The same total in the overweight category masks two entries and two exits. Phase 3 already used the lower-inclusive definitions for subgroup evaluation. The stored v1 categories remain the historical reference.

**Plain English.** Checking totals alone would have missed two movements in each direction. The review checked each label against the original record, which made the correction traceable.

## Verification performed

| Evidence | Technical explanation | Plain English |
|---|---|---|
| [ETL tests](../../tests/test_etl.py) | Twelve controlled tests and one archived reconciliation passed, including malformed records, nulls, altered fields, duplicates, boundary values and invalid exports. | The pipeline handled deliberately difficult examples as well as the actual file. |
| Command-line replay | Two temporary exports from outside the repository produced byte-identical cleaned files and reports. An existing destination and a missing smoking value caused non-zero exits. | The same input produced the same files. Faulty input stopped before export. |
| [Phase 2](../statistical_validation/methodology_and_limitations.md) | The independent appendix reproduced 752 descriptive rows and 73 statistical result rows from v1. | The earlier statistical evidence still matches its source. |
| [Phase 3](../machine_learning_validation/machine_learning_validation_report.md) | All 153 comparison, fold, subgroup and importance rows matched on rerun. Seven model tests passed. Holdout R² 0.8843, MAE $2,549.17, RMSE $4,610.65 and five-fold mean R² 0.8386 reproduced. | The original model still gives the previously documented results. Its average absolute miss remains about $2,549. |
| [Local dashboard check](../../tests/test_dashboard_smoke.py) | Streamlit AppTest opened all six pages, checked the 1,337-row summary, data preview, 274-record smoker filter, download control, model metric and default prediction. | The main local user journeys still work. This check did not download a file in a browser, test every filter or contact the live app. |

The full automated suite passed **21 tests**. Matplotlib emitted dependency deprecation warnings and Streamlit reported its local test context. Neither produced a failed assertion. The application still reads v1 and retains the interpretation limitations documented in earlier phases.

## Organisation and remaining limits

The original structure is adequate. The revised module sits alongside the separate Phase 3 validation script in `src/v2/`. Tests use the existing `tests/` directory. No module, dataset or model was moved. Only aggregate validation evidence is kept in this report directory. A row-level export is optional and should stay in an appropriate local location.

- **Identity.** No stable personal identifier is available. Removing an exact repeat follows v1 practice. It may remove a genuine identical observation and cannot identify every repeated individual.
- **Coverage.** The historical ranges describe this dataset. They are neither population limits nor medical advice. Additional categories or coverage outside the original scope need an explicit review before changing the rules.
- **Missing data.** This cohort required no missing-data exclusions. The strict policy pauses new files for source review. It does not implement imputation or estimate the bias of any future exclusion.
- **Operational scope.** The ETL keeps a small CSV in memory. It does not implement streaming, a database or automatic deployment. A disk or permission error during export can leave a partial new directory. Use a fresh destination after resolving the error.
- **Version choice.** Phase 2 and Phase 3 checks validate the original v1 evidence. They do not indicate that the dashboard has switched datasets. The direct nine-column comparison establishes which fields are unchanged.
