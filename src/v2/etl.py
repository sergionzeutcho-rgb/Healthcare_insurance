"""Phase 4 CSV validation. Recompute by default, export only to a new destination."""
import argparse
import csv
import hashlib
import logging
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/v1/raw/insurance.csv"
HISTORICAL = ROOT / "data/v1/processed/insurance_clean.csv"
EVIDENCE = ROOT / "reports/data_quality/data_validation_results.csv"
RAW_SHA = "6e3894cf7d9210613f62c866684055decea694345cd4f244ecd7167041578c68"
FIELDS = ["age", "sex", "bmi", "children", "smoker", "region", "charges"]
OUTPUT = FIELDS + ["age_group", "bmi_category", "is_parent"]
LEVELS = {
    "sex": {"female", "male"},
    "smoker": {"no", "yes"},
    "region": {"northeast", "northwest", "southeast", "southwest"},
}
NUMERIC = {"age": "int64", "children": "int64", "bmi": "float64", "charges": "float64"}
# Minima and maxima in the frozen v1 cohort. Exceptions trigger review, not deletion.
REFERENCE = {"age": (18, 64), "bmi": (15.96, 53.13), "children": (0, 5),
             "charges": (1121.8739, 63770.42801)}
LOG = logging.getLogger(__name__)


def extract(path: Path) -> tuple[pd.DataFrame, str]:
    """Parse text first so pandas cannot silently infer an index or rename headers."""
    if not path.is_file():
        raise FileNotFoundError(f"Input CSV not found: {path.name}")
    data = path.read_bytes()
    digest = hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()
    try:
        reader = csv.reader(StringIO(data.decode("utf-8-sig"), newline=""), strict=True)
        header = next(reader, [])
        if len(header) != len(set(header)):
            raise ValueError("Duplicate column names in CSV header.")
        if set(header) != set(FIELDS):
            missing = sorted(set(FIELDS) - set(header))
            extra = len(set(header) - set(FIELDS))
            raise ValueError(f"Expected seven columns. Missing: {missing}. Unexpected columns: {extra}.")
        rows = []
        for i, row in enumerate(reader, 2):
            if len(row) != len(header):
                raise ValueError(f"Record {i}: expected 7 fields, found {len(row)}.")
            rows.append(row)
    except UnicodeDecodeError as exc:
        raise ValueError("Expected a UTF-8 CSV file.") from exc
    except csv.Error as exc:
        raise ValueError(f"Malformed CSV near line {reader.line_num}. Check quoting.") from exc
    if not rows:
        raise ValueError("Input CSV contains no data records.")
    LOG.info("Read %d rows and %d columns.", len(rows), len(header))
    return pd.DataFrame(rows, columns=header, dtype="string")[FIELDS], digest


def reject(mask: pd.Series, field: str, reason: str) -> None:
    """Identify bad records without logging individual field values."""
    if mask.any():
        first = int(np.flatnonzero(mask)[0]) + 2
        raise ValueError(f"{field}: {reason}. Affected rows: {int(mask.sum())}. First record: {first}.")


def standardise(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate every field before removing duplicates. Never impute missing data."""
    result = frame.copy()
    for col in FIELDS:
        text = frame[col].astype("string").str.strip()
        lower = text.str.lower()
        reject(text.isna() | lower.isin(["", "na", "n/a", "null", "none", "nan", "<na>"]),
               col, "missing value")
        if col in LEVELS:
            reject(~lower.isin(LEVELS[col]), col, f"expected one of {sorted(LEVELS[col])}")
            result[col] = lower
        else:
            number = pd.to_numeric(text, errors="coerce").astype("float64")
            reject(~np.isfinite(number), col, "expected a finite number")
            if NUMERIC[col] == "int64":
                reject(number % 1 != 0, col, "expected a whole number")
            result[col] = number

    reject(~result.age.between(18, 100), "age", "outside the v1 age bands (18 to 100)")
    reject(~result.children.between(0, 5), "children", "outside the project range (0 to 5)")
    reject((result.bmi <= 0) | (result.bmi > 100), "bmi", "expected above 0 and at most 100")
    reject(result.charges < 0, "charges", "expected a non-negative charge")
    return result.astype(NUMERIC)


def add_features(clean: pd.DataFrame) -> pd.DataFrame:
    """Apply the original age bands and the lower-inclusive BMI definitions."""
    result = clean.copy()
    result["age_group"] = pd.cut(clean.age, [17, 25, 35, 45, 55, 65, 100],
                                 labels=["18-25", "26-35", "36-45", "46-55", "56-65", "66+"]).astype("string")
    result["bmi_category"] = pd.cut(clean.bmi, [0, 18.5, 25, 30, np.inf], right=False,
                                    labels=["underweight", "normal", "overweight", "obese"]).astype("string")
    result["is_parent"] = (clean.children > 0).astype("int64")
    return result


def validate_output(output: pd.DataFrame, retained: pd.DataFrame) -> None:
    """Check order, values, uniqueness and types against the retained source records."""
    if list(output.columns) != OUTPUT or output.empty:
        raise ValueError("Output must contain the ten expected columns in order and at least one row.")
    if output.isna().any().any() or output.duplicated(FIELDS).any():
        raise ValueError("Output contains missing values or duplicate source records.")
    if not output[FIELDS].equals(retained):
        raise ValueError("Output changed retained values, data types, row count or order.")
    if not output.equals(add_features(retained)):
        raise ValueError("Derived labels or parent flag are inconsistent with the source fields.")


def as_csv(frame: pd.DataFrame) -> str:
    return frame.to_csv(index=False, lineterminator="\n")


def read_output(text: str) -> pd.DataFrame:
    types = {col: "string" for col in [*LEVELS, "age_group", "bmi_category"]}
    return pd.read_csv(StringIO(text), dtype={**types, **NUMERIC, "is_parent": "int64"},
                       float_precision="round_trip")


def prepare(source: Path) -> tuple[str, str]:
    """Return validated output and aggregate evidence as deterministic CSV text."""
    raw, digest = extract(source)
    reference = source.resolve() == RAW.resolve()
    if reference and digest != RAW_SHA:
        raise ValueError("The archived raw CSV has changed. Review the source before processing.")
    normal = standardise(raw)
    retained = normal.drop_duplicates(keep="first").reset_index(drop=True)
    removed = len(raw) - len(retained)
    LOG.info("Removed %d full-row duplicates after standardisation.", removed)
    output = add_features(retained)
    validate_output(output, retained)
    clean_csv = as_csv(output)
    validate_output(read_output(clean_csv), retained)

    checks = []

    def check(name: str, observed: object, expected: object, status: str = "PASS") -> None:
        if status == "PASS" and isinstance(expected, int) and observed != expected:
            raise ValueError(f"{name}: expected {expected}, observed {observed}.")
        checks.append((name, status, observed, expected))

    check("input_sha256_lf", digest, RAW_SHA if reference else "custom input", "PASS" if reference else "INFO")
    check("input_rows", len(raw), "at least 1")
    check("input_columns", len(raw.columns), 7)
    check("records_with_seven_fields", int(raw.count(axis=1).eq(7).sum()), len(raw))
    check("missing_required_cells", int(normal.isna().sum().sum()), 0)
    check("valid_numeric_types", sum(str(normal[c].dtype) == t for c, t in NUMERIC.items()), 4)
    for col, allowed in LEVELS.items():
        check(f"{col}_invalid", int((~normal[col].isin(allowed)).sum()), 0)
        check(f"{col}_normalised_cells", int((raw[col] != normal[col]).sum()), "recorded", "INFO")
    for col, (low, high) in REFERENCE.items():
        count = int((~normal[col].between(low, high)).sum())
        check(f"{col}_outside_v1_range", count, f"0 outside [{low}, {high}]", "REVIEW" if count else "PASS")
        if count:
            LOG.warning("%s: %d values outside historical range. Review before use.", col, count)
    check("input_exact_repeats", int(raw.duplicated().sum()), "recorded", "INFO")
    check("normalised_duplicates_removed", removed, "keep first", "INFO")
    check("output_rows", len(output), len(raw) - removed)
    check("output_columns", len(output.columns), 10)
    check("output_missing_cells", int(output.isna().sum().sum()), 0)
    check("output_duplicate_rows", int(output.duplicated(FIELDS).sum()), 0)
    check("derived_fields", len(output.columns.difference(FIELDS)), 3)
    check("csv_round_trip", "exact match", "exact match")
    for category, count in output.bmi_category.value_counts().sort_index().items():
        check(f"bmi_count_{category}", int(count), "recorded", "INFO")

    if reference:
        old = read_output(HISTORICAL.read_text(encoding="utf-8"))
        unchanged = [c for c in OUTPUT if c != "bmi_category"]
        if not old[unchanged].equals(output[unchanged]):
            raise ValueError("Unexpected difference from v1 outside BMI category, including row order.")
        changed = old.bmi_category != output.bmi_category
        if changed.isna().any() or not np.array_equal(changed, output.bmi.isin([18.5, 25, 30])):
            raise ValueError("BMI category changes differ from the expected boundary records.")
        check("unchanged_v1_columns_in_order", len(unchanged), 9)
        check("bmi_labels_changed_vs_v1", int(changed.sum()), "only at 18.5, 25 and 30")
        for boundary in (18.5, 25, 30):
            check(f"bmi_changes_at_{boundary}", int((changed & output.bmi.eq(boundary)).sum()),
                  "recorded", "INFO")
    check("output_sha256_lf", hashlib.sha256(clean_csv.encode()).hexdigest(), "recorded", "INFO")
    LOG.info("Validated %d rows, %d columns and CSV round trip.", *output.shape)
    return clean_csv, as_csv(pd.DataFrame(checks, columns=["check", "status", "observed", "expected"]))

def run(source: Path = RAW, destination: Path | None = None) -> None:
    """Without an export directory, verify the archived input and saved QA evidence."""
    if destination is None and source.resolve() != RAW.resolve():
        raise ValueError("Use --output-dir with a custom input.")
    clean_csv, report_csv = prepare(source)
    if destination is None:
        if EVIDENCE.read_text(encoding="utf-8") != report_csv:
            raise ValueError("Validation results differ from the archived Phase 4 evidence.")
        LOG.info("All checks match the archived results. No files written.")
        return

    # Creating the directory exclusively prevents a rerun from replacing either file.
    if destination.exists():
        raise FileExistsError("Output directory already exists. Choose a new directory.")
    destination.mkdir(parents=True, exist_ok=False)
    for name, content in [("insurance_clean.csv", clean_csv),
                          ("data_validation_results.csv", report_csv)]:
        with (destination / name).open("x", encoding="utf-8", newline="") as handle:
            handle.write(content)
    LOG.info("Exported a cleaned CSV and validation report to %s.", destination.name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=RAW, help="UTF-8 CSV with the seven v1 fields")
    parser.add_argument("--output-dir", type=Path, help="New directory for both CSV files")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        run(args.input, args.output_dir)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"ETL stopped: {exc}\n")


if __name__ == "__main__":
    main()
