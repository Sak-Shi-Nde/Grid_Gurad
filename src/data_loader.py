"""Data loading and Module A (Data Understanding) utilities for GridGuard.

This module safely reads immutable raw electricity consumption CSV files
(without modifying anything in ``data/raw/``), standardizes column names into
GridGuard's canonical schema, and generates a structured Data Quality Report.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Canonical column names used across the GridGuard pipeline
CANONICAL_COLUMNS = ("consumer_id", "timestamp", "consumption_kwh")

# Flexible alias mapping (lowercased, stripped) -> canonical column name
COLUMN_ALIASES: dict[str, str] = {
    "lclid": "consumer_id",
    "consumer_id": "consumer_id",
    "cons_no": "consumer_id",
    "meter_id": "consumer_id",
    "household_id": "consumer_id",
    "datetime": "timestamp",
    "tstp": "timestamp",
    "timestamp": "timestamp",
    "date_time": "timestamp",
    "date": "timestamp",
    "kwh/hh (per half hour)": "consumption_kwh",
    "energy(kwh/hh)": "consumption_kwh",
    "kwh/hh": "consumption_kwh",
    "consumption_kwh": "consumption_kwh",
    "consumption": "consumption_kwh",
    "kwh": "consumption_kwh",
    "usage": "consumption_kwh",
    "stdortou": "tariff_type",
    "tariff_type": "tariff_type",
    "tariff": "tariff_type",
}

COLUMN_DESCRIPTIONS: dict[str, str] = {
    "consumer_id": (
        "Unique anonymized smart-meter / household identifier "
        "(e.g., LCLid such as MAC000002)."
    ),
    "timestamp": (
        "Measurement timestamp indicating the end of each recording interval "
        "(half-hourly in the Low Carbon London dataset)."
    ),
    "consumption_kwh": (
        "Electricity consumed during the preceding measurement interval, "
        "measured in kilowatt-hours (kWh)."
    ),
    "tariff_type": (
        "Optional electricity tariff plan: 'Std' (standard flat rate) or "
        "'ToU' (dynamic Time-of-Use pricing trial)."
    ),
}


def discover_raw_files(
    raw_dir: str | Path = Path("data/raw"),
    pattern: str = "LCL-*.csv",
) -> list[Path]:
    """Discover raw consumption CSV files in ``raw_dir`` sorted by name."""
    directory = Path(raw_dir)
    if not directory.exists():
        raise FileNotFoundError(f"Raw data directory does not exist: {directory}")
    files = sorted(directory.glob(pattern))
    if not files:
        files = sorted(directory.glob("*.csv"))
    if not files:
        raise FileNotFoundError(
            f"No CSV files matching '{pattern}' or '*.csv' found in {directory}"
        )
    logger.info("Discovered %d raw CSV file(s) in %s", len(files), directory)
    return files


def standardize_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column whitespace and map known aliases to canonical names.

    Raises:
        ValueError: If any required canonical column is missing after mapping
            or if the DataFrame is empty.
    """
    if df.empty:
        raise ValueError("Input DataFrame is empty.")

    renamed = df.copy()
    new_cols: list[str] = []
    seen_targets: set[str] = set()
    for col in renamed.columns:
        cleaned = str(col).strip()
        mapped = COLUMN_ALIASES.get(cleaned.lower(), cleaned)
        if mapped in seen_targets and mapped in CANONICAL_COLUMNS:
            raise ValueError(
                f"Ambiguous columns map to the same canonical field '{mapped}'."
            )
        seen_targets.add(mapped)
        new_cols.append(mapped)
    renamed.columns = new_cols

    missing = [c for c in CANONICAL_COLUMNS if c not in renamed.columns]
    if missing:
        raise ValueError(
            f"Missing required column(s) after schema mapping: {missing}. "
            f"Found columns: {list(renamed.columns)}"
        )

    # Strip surrounding whitespace on string columns without coercing numeric types yet
    for col in ("consumer_id", "tariff_type"):
        if col in renamed.columns:
            renamed[col] = renamed[col].astype("string").str.strip()

    return renamed


def load_raw_consumption_csv(
    file_path: str | Path,
    nrows: int | None = None,
) -> pd.DataFrame:
    """Load a single raw CSV file safely and standardize its column names."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {path}")

    df = pd.read_csv(path, nrows=nrows, low_memory=False)
    return standardize_schema(df)


def load_raw_directory(
    raw_dir: str | Path = Path("data/raw"),
    pattern: str = "LCL-*.csv",
    max_files: int | None = None,
    sample_consumers: int | None = None,
    random_state: int = 42,
) -> pd.DataFrame:
    """Load one or more raw CSV partitions and optionally sample consumers.

    Sampling by ``consumer_id`` (instead of random rows) preserves continuous
    time-series histories for each selected household.
    """
    files = discover_raw_files(raw_dir=raw_dir, pattern=pattern)
    if max_files is not None:
        if max_files < 1:
            raise ValueError("max_files must be >= 1.")
        files = files[:max_files]

    frames: list[pd.DataFrame] = []
    for fpath in files:
        logger.info("Reading raw partition: %s", fpath.name)
        frames.append(load_raw_consumption_csv(fpath))

    combined = pd.concat(frames, ignore_index=True)

    if sample_consumers is not None:
        if sample_consumers < 1:
            raise ValueError("sample_consumers must be >= 1.")
        unique_ids = combined["consumer_id"].dropna().unique()
        if sample_consumers < len(unique_ids):
            rng = np.random.default_rng(random_state)
            chosen = set(
                rng.choice(unique_ids, size=sample_consumers, replace=False).tolist()
            )
            combined = combined[combined["consumer_id"].isin(chosen)].reset_index(
                drop=True
            )
            logger.info(
                "Sampled %d consumers (%d rows) from %d total consumers.",
                sample_consumers,
                len(combined),
                len(unique_ids),
            )

    return combined


def load_tariff_schedule(
    tariff_path: str | Path = Path("data/raw/Tariffs.xlsx"),
) -> pd.DataFrame:
    """Load the official Low Carbon London dynamic ToU tariff schedule."""
    path = Path(tariff_path)
    if not path.exists():
        raise FileNotFoundError(f"Tariff file not found: {path}")
    df = pd.read_excel(path)
    df.columns = [str(c).strip() for c in df.columns]
    if "TariffDateTime" in df.columns:
        df["TariffDateTime"] = pd.to_datetime(df["TariffDateTime"], errors="coerce")
    return df


def generate_data_quality_report(df: pd.DataFrame) -> dict[str, Any]:
    """Compute a comprehensive Module A data quality profile without altering ``df``.

    Inspects dimensions, data types, missing/sentinel values (e.g. ``'Null'``),
    exact and key-level duplicates, invalid/negative readings, date span,
    unique consumer counts, and consumption distribution percentiles.
    """
    standardized = standardize_schema(df)

    # Identify null/sentinel markers in consumption before numeric coercion
    raw_consumption = standardized["consumption_kwh"]
    if pd.api.types.is_string_dtype(raw_consumption) or raw_consumption.dtype == object:
        stripped = raw_consumption.astype("string").str.strip()
        sentinel_null_mask = stripped.str.lower().isin({"null", "na", "nan", "none", ""})
    else:
        sentinel_null_mask = pd.Series(False, index=standardized.index)

    numeric_consumption = pd.to_numeric(raw_consumption, errors="coerce")
    non_numeric_mask = numeric_consumption.isna() & raw_consumption.notna() & (~sentinel_null_mask)
    parsed_timestamps = pd.to_datetime(standardized["timestamp"], errors="coerce")

    valid_vals = numeric_consumption.dropna()
    percentiles = (
        valid_vals.quantile([0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0]).to_dict()
        if not valid_vals.empty
        else {}
    )

    missing_summary: dict[str, dict[str, float | int]] = {}
    total_rows = len(standardized)
    for col in standardized.columns:
        null_count = int(standardized[col].isna().sum())
        if col == "consumption_kwh":
            null_count += int(sentinel_null_mask.sum())
        missing_summary[col] = {
            "missing_count": null_count,
            "missing_pct": round((null_count / total_rows) * 100.0, 4)
            if total_rows > 0
            else 0.0,
        }

    tariff_breakdown: dict[str, int] = {}
    if "tariff_type" in standardized.columns:
        tariff_breakdown = {
            str(k): int(v)
            for k, v in standardized["tariff_type"].value_counts(dropna=False).items()
        }

    report: dict[str, Any] = {
        "row_count": int(total_rows),
        "column_count": int(standardized.shape[1]),
        "columns": list(standardized.columns),
        "dtypes": {col: str(dtype) for col, dtype in standardized.dtypes.items()},
        "column_descriptions": {
            col: COLUMN_DESCRIPTIONS.get(col, "Dataset auxiliary column.")
            for col in standardized.columns
        },
        "unique_consumers": int(standardized["consumer_id"].nunique(dropna=True)),
        "tariff_breakdown": tariff_breakdown,
        "date_range": {
            "min_timestamp": str(parsed_timestamps.min())
            if parsed_timestamps.notna().any()
            else None,
            "max_timestamp": str(parsed_timestamps.max())
            if parsed_timestamps.notna().any()
            else None,
            "invalid_timestamps": int(parsed_timestamps.isna().sum()),
            "span_days": int(
                (parsed_timestamps.max() - parsed_timestamps.min()).days
            )
            if parsed_timestamps.notna().any()
            else 0,
        },
        "missing_values": missing_summary,
        "duplicates": {
            "exact_duplicate_rows": int(standardized.duplicated().sum()),
            "duplicate_consumer_timestamp_keys": int(
                standardized.duplicated(subset=["consumer_id", "timestamp"]).sum()
            ),
        },
        "reading_validity": {
            "sentinel_null_strings": int(sentinel_null_mask.sum()),
            "non_numeric_unparseable": int(non_numeric_mask.sum()),
            "negative_readings": int((valid_vals < 0).sum()),
            "zero_readings": int((valid_vals == 0).sum()),
            "zero_readings_pct": round(
                float((valid_vals == 0).mean() * 100.0), 4
            )
            if not valid_vals.empty
            else 0.0,
        },
        "consumption_stats": {
            "count_valid": int(valid_vals.count()),
            "mean": round(float(valid_vals.mean()), 6) if not valid_vals.empty else None,
            "std": round(float(valid_vals.std()), 6) if not valid_vals.empty else None,
            "min": round(float(valid_vals.min()), 6) if not valid_vals.empty else None,
            "median": round(float(valid_vals.median()), 6) if not valid_vals.empty else None,
            "max": round(float(valid_vals.max()), 6) if not valid_vals.empty else None,
            "skewness": round(float(valid_vals.skew()), 4) if len(valid_vals) > 2 else None,
            "percentiles": {str(k): round(float(v), 6) for k, v in percentiles.items()},
        },
    }
    return report


def format_data_quality_report_markdown(report: dict[str, Any]) -> str:
    """Format a Data Quality Report dictionary into clean GitHub Markdown."""
    lines: list[str] = [
        "# GridGuard — Module A: Data Quality Report",
        "",
        "## 1. Dataset Overview",
        f"- **Total Rows:** {report['row_count']:,}",
        f"- **Total Columns:** {report['column_count']}",
        f"- **Unique Consumers:** {report['unique_consumers']:,}",
        f"- **Date Range:** {report['date_range']['min_timestamp']} to "
        f"{report['date_range']['max_timestamp']} ({report['date_range']['span_days']} days)",
        f"- **Invalid Timestamps:** {report['date_range']['invalid_timestamps']:,}",
        "",
        "## 2. Column Schema & Meaning",
        "| Column | Raw Dtype | Description |",
        "| :--- | :--- | :--- |",
    ]
    for col in report["columns"]:
        lines.append(
            f"| `{col}` | `{report['dtypes'][col]}` | {report['column_descriptions'][col]} |"
        )

    lines.extend(
        [
            "",
            "## 3. Missing Values & Duplicates",
            "| Column | Missing / Null Count | Missing (%) |",
            "| :--- | ---: | ---: |",
        ]
    )
    for col, stats in report["missing_values"].items():
        lines.append(
            f"| `{col}` | {stats['missing_count']:,} | {stats['missing_pct']:.4f}% |"
        )

    dup = report["duplicates"]
    val = report["reading_validity"]
    stats = report["consumption_stats"]
    lines.extend(
        [
            "",
            f"- **Exact Duplicate Rows:** {dup['exact_duplicate_rows']:,}",
            f"- **Duplicate `(consumer_id, timestamp)` Keys:** "
            f"{dup['duplicate_consumer_timestamp_keys']:,}",
            "",
            "## 4. Reading Validity Checks",
            f"- **Sentinel `'Null'`/`'NA'` Strings:** {val['sentinel_null_strings']:,}",
            f"- **Non-numeric Unparseable Readings:** {val['non_numeric_unparseable']:,}",
            f"- **Negative Readings (< 0 kWh):** {val['negative_readings']:,}",
            f"- **Zero Readings (== 0 kWh):** {val['zero_readings']:,} "
            f"({val['zero_readings_pct']:.2f}%)",
            "",
            "## 5. Consumption Distribution Summary (kWh / half-hour)",
            f"- **Valid Readings:** {stats['count_valid']:,}",
            f"- **Mean:** {stats['mean']}",
            f"- **Std Dev:** {stats['std']}",
            f"- **Min / Median / Max:** {stats['min']} / {stats['median']} / {stats['max']}",
            f"- **Skewness:** {stats['skewness']}",
        ]
    )
    if report["tariff_breakdown"]:
        lines.extend(["", "## 6. Tariff Breakdown"])
        for tariff, count in report["tariff_breakdown"].items():
            lines.append(f"- **`{tariff}`:** {count:,} rows")

    return "\n".join(lines) + "\n"
