# Reproducing the Phase 4 ETL

[Assessment](data_quality_assessment.md) · [Recorded results](data_validation_results.csv) · [Python module](../../src/v2/etl.py) · [Tests](../../tests/test_etl.py)

**ETL means extract, transform and load.** In this project that means reading a source file, checking and standardising each record, then optionally writing a new cleaned file and a summary of the checks. Verification is the default. The original files remain in place.

## 1. Environment and commands

Use the repository root and an activated environment. The ETL and ETL unit tests were run under Python 3.12.8 with pandas 2.1.1 and NumPy 1.26.1. The remaining ETL imports use the Python standard library. For a separate ETL-only environment, install the two packages with the command below.

```shell
python -m pip install pandas==2.1.1 numpy==1.26.1
```

### Verify the historical input without writing files

```shell
python -B src/v2/etl.py
```

The module locates [the raw CSV](../../data/v1/raw/insurance.csv), [the processed v1 CSV](../../data/v1/processed/insurance_clean.csv) and [the saved report](data_validation_results.csv) from its own location. It reconstructs v2, compares retained values with v1 and checks that the regenerated report matches the saved report. A successful run logs 1,338 rows read, one repeat removed and 1,337 rows with ten columns validated. Exit code zero means the checks completed.

### Export the revised dataset

```shell
python -B src/v2/etl.py --output-dir data/v2/processed
```

Choose an **absent directory** on every export. Even a pre-existing empty directory is refused. For a second run, choose a different path such as `data/v2/replay`. Do not use the v1 scripts or the original notebook save cell for these checks.

| New file in the chosen directory | Technical explanation | Plain English |
|---|---|---|
| `insurance_clean.csv` | UTF-8, LF line endings, one header, ten ordered fields and no index. For the bundled input, 1,337 records. | This is the separate dataset with the revised BMI labels. |
| `data_validation_results.csv` | Aggregate checks with columns `check`, `status`, `observed` and `expected`. For the bundled file, 34 entries. | This tells you what was checked, what happened and what needs review. |

The row-level export is deliberately separate from the committed reports. Keep any new personal or restricted source files and exports out of version control.

### Process a different input

```shell
python -B src/v2/etl.py --input path/to/source.csv --output-dir path/to/new_run
```

Replace both example paths. Relative user-supplied paths start from the working directory. A custom file must use a new output directory. The same field rules apply, but no claim of equality to the historical sample is made. The archived hash, row-level v1 reconciliation and comparison with the bundled report apply only to the original input. A copied file at another path is a custom run.

### Run automated checks

```shell
python -B -m unittest discover -s tests -p "test_etl.py" -v
```

For the full project checks, use the project environment with the [application dependencies](../../requirements.txt) and the [Phase 3 validation versions](../machine_learning_validation/machine_learning_validation_report.md#7-reproduction-and-evidence-guide). The full run used Streamlit 1.40.2, scikit-learn 1.3.1, SciPy 1.13.1 and joblib 1.5.3. The latter two differ from the original requirements. No packages or pins were changed in Phase 4.

```shell
python -B -m unittest discover -s tests -v
python -B src/v2/validate_models.py --check
```

The first command runs the ETL, existing model and local dashboard tests. The second repeats all model comparisons in memory. To repeat the statistical checks, run the [Phase 2 calculation appendix](../statistical_validation/methodology_and_limitations.md#4-reproduce-the-checks) from the root. These checks require the trusted original files. They do not deploy anything.

## 2. Input contract

Supply a comma-separated UTF-8 file with a header and at least one data record. A UTF-8 byte order mark is accepted. Use exactly the seven lowercase column names below, once each. Column order may vary. Every record must have seven fields, including quoted fields where needed. Additional columns, blank records, repeated header names and malformed quoting stop the run.

| Field | Technical rule | Plain English |
|---|---|---|
| `age` | Whole number from 18 to 100 inclusive, stored as int64. | The original age bands cover these adult ages. Values above the observed age of 64 are flagged. |
| `sex` | String from the source vocabulary `female`, `male`. | These are the two codes supplied by this file. An unfamiliar code requires a review of the data definition. |
| `bmi` | Finite float64 greater than zero and at most 100. | BMI can contain decimals. This checks compatibility with the project scope. It is not a clinical classification rule for new populations. |
| `children` | Whole number 0–5 inclusive, int64. | The existing project supports these counts. A larger count needs a scope review, even if it is genuine. |
| `smoker` | String `yes` or `no`. | The programme cannot infer smoking status from a blank or another code. |
| `region` | String `northeast`, `northwest`, `southeast` or `southwest`. | Only the four recorded region names are recognised. |
| `charges` | Finite non-negative float64, USD by project convention. | Use a numeric amount without currency symbols or thousands separators. Review unusually low or high values. |

**Missing data.** Empty cells, whitespace, null objects and the text markers `NA`, `N/A`, `NULL`, `None`, `NaN` and `<NA>` are rejected case-insensitively. Decimal representations of whole numbers such as `31.0` are accepted for integer fields. Fractional counts, non-numeric input and infinities fail validation.

**Historical range flags.** The raw reference minima and maxima are age 18–64, BMI 15.96–53.13, children 0–5 and charges $1,121.8739–$63,770.42801. Values outside those historical ranges that pass the wider project rules are retained with a `REVIEW` status. Counts use input rows before deduplication. An unusual observation is a reason to investigate its source, not sufficient grounds to delete it.

## 3. Processing order and controls

| Function or check | Technical explanation | Plain English |
|---|---|---|
| `extract` | Read each CSV record as strings. Verify the header, record width and encoding before conversion. Record SHA-256 after normalising CRLF to LF. | Check that the file has the expected layout. A fingerprint detects changes while allowing Windows and Unix line endings. |
| `standardise` | Use nullable strings, trim whitespace and lowercase categorical fields. Check for missing tokens, invalid values and non-integral counts before casting. | Standardise harmless formatting differences and stop on values that need a decision. |
| `prepare` | Compare the seven typed, normalised fields. Keep the first full match in source order. No charge clipping or missing-value imputation. | Remove repeated records without combining different charges for people who share characteristics. |
| `add_features` | Add age and BMI bands and a binary child-count indicator. Retain the original numeric values. | Make grouped summaries possible without losing the underlying measurements. |
| `validate_output` | Check names, order, types, nulls, duplicates, retained values and derived labels. Re-read generated CSV text with round-trip float parsing and repeat validation. | Verify that saving the table does not change its numbers, labels or order. |
| Archived comparison | Check every retained field except the corrected BMI labels against v1. Require those differences to occur exactly at 18.5, 25 and 30. | Confirm that the correction has no unrelated effects. |
| `run` | Compare deterministic evidence in memory or create a new directory and use exclusive file creation. | A normal verification leaves the project untouched. Export cannot replace an existing destination. |

**Output order** is `age, sex, bmi, children, smoker, region, charges, age_group, bmi_category, is_parent`. The three derived fields are defined below.

- **Age group** uses 18–25, 26–35, 36–45, 46–55, 56–65 and 66+ up to the accepted maximum of 100. Each integer age belongs to one group.
- **BMI category** uses underweight below 18.5, normal from 18.5 to below 25, overweight from 25 to below 30 and obese from 30 upwards. These labels follow the original project definitions.
- **Parent indicator** is one for a positive recorded child count and zero otherwise. It carries no further inference about family status.

## 4. Interpreting a run

| Status or event | Technical meaning | What the analyst should do |
|---|---|---|
| PASS | A validation condition was satisfied. | Use alongside the other checks. A pass cannot establish the truth of the source. |
| INFO | A count, transformation or fingerprint was recorded. | Compare with earlier runs and investigate unexpected changes. |
| REVIEW | A valid numeric observation lies outside the archived range. The row is retained. | Check source definitions and decide whether the new coverage is appropriate. |
| Non-zero exit | A file, structural, value, reconciliation or export error occurred. Validation errors stop before export. | Read the logged field, count and first affected record where supplied. Correct a working copy or investigate an unexpected source change. Never edit the historical snapshot to make a check pass. |

A record number counts the header as record 1. For example, a missing smoking value on the first data record produces `smoker: missing value. Affected rows: 1. First record: 2.` The log omits individual field contents. The pipeline stops at the first failing rule, so another run may identify further problems.

For the supplied data the v2 cleaned CSV has SHA-256 `57f3dff819b8ee4247c824a1c363d12b44573f947d56e9f4d12d63742c6dceac` with LF line endings. The archived report includes the same fingerprint. If a new software version changes CSV formatting, inspect the parsed table and environment before deciding whether a new evidence version is justified.
