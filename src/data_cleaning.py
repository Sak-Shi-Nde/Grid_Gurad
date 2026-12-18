"""Data preprocessing and validation utilities (Module B) for GridGuard.

This module cleans standardized consumption data while strictly preserving
extreme positive values (candidate anomalies) and recording every cleaning
decision in an auditable preprocessing log.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data_loader import standardize_schema

logger = logging.getLogger(__name__)


def clean_consumption_data(
    df: pd.DataFrame,
    expected_freq_minutes: float = 30.0,
    impute_short_gaps: bool = False,
    max_impute_steps: int = 2,
    save_processed_path: str | Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Preprocess raw smart-meter consumption readings without deleting outliers.

    Steps applied in order:
    1. Standardize schema and strip string whitespace.
    2. Convert ``timestamp`` to ``datetime64[ns]`` and remove unparseable rows.
    3. Convert ``consumption_kwh`` to numeric; flag sentinel nulls/non-numeric.
    4. Flag and nullify negative readings (``< 0`` kWh) as invalid meter values.
    5. Remove exact duplicate rows and duplicate ``(consumer_id, timestamp)`` keys.
    6. Sort chronologically by ``(consumer_id, timestamp)``.
    7. Detect irregular timestamp intervals / missing time gaps per consumer.
    8. Optionally interpolate short isolated gaps (<= ``max_impute_steps``) while
       setting ``is_imputed = True`` so imputed points remain transparent.
    9. Inspect extreme high values (>99.9th percentile) without removing them.
    """
    working = standardize_schema(df)
    initial_rows = len(working)

    # 1. Drop rows missing consumer_id
    missing_consumer_mask = working["consumer_id"].isna() | (
        working["consumer_id"].astype("string").str.strip() == ""
    )
    dropped_missing_consumer = int(missing_consumer_mask.sum())
    if dropped_missing_consumer:
        working = working[~missing_consumer_mask].copy()

    # 2. Convert timestamp and remove invalid timestamps
    working["timestamp"] = pd.to_datetime(working["timestamp"], errors="coerce")
    invalid_ts_count = int(working["timestamp"].isna().sum())
    if invalid_ts_count:
        working = working[working["timestamp"].notna()].copy()

    # 3. Parse numeric consumption safely
    raw_vals = working["consumption_kwh"]
    if pd.api.types.is_string_dtype(raw_vals) or raw_vals.dtype == object:
        cleaned_str = raw_vals.astype("string").str.strip()
        working["consumption_kwh"] = pd.to_numeric(cleaned_str, errors="coerce")
    else:
        working["consumption_kwh"] = pd.to_numeric(raw_vals, errors="coerce")

    invalid_numeric_count = int(working["consumption_kwh"].isna().sum())

    # 4. Validate against negative consumption (invalid physical meter readings)
    negative_mask = working["consumption_kwh"] < 0
    negative_count = int(negative_mask.sum())
    if negative_count:
        working.loc[negative_mask, "consumption_kwh"] = np.nan

    # 5. Deduplicate exact rows first, then conflicting (consumer_id, timestamp) keys
    before_exact_dup = len(working)
    working = working.drop_duplicates().copy()
    exact_duplicates_removed = before_exact_dup - len(working)

    # Prefer non-null rows when resolving duplicate (consumer_id, timestamp) keys
    working["_has_val"] = working["consumption_kwh"].notna()
    working = working.sort_values(
        by=["consumer_id", "timestamp", "_has_val"],
        ascending=[True, True, False],
        kind="mergesort",
    )
    before_key_dup = len(working)
    working = working.drop_duplicates(
        subset=["consumer_id", "timestamp"], keep="first"
    ).drop(columns=["_has_val"])
    key_duplicates_removed = before_key_dup - len(working)

    # 6. Sort strictly by consumer and timestamp
    working = working.sort_values(
        by=["consumer_id", "timestamp"], ascending=[True, True], kind="mergesort"
    ).reset_index(drop=True)

    # 7. Detect inconsistent timestamp intervals per consumer
    delta_minutes = (
        working.groupby("consumer_id", sort=False)["timestamp"]
        .diff()
        .dt.total_seconds()
        .div(60.0)
    )
    working["interval_minutes"] = delta_minutes
    irregular_mask = delta_minutes.notna() & (
        (delta_minutes - expected_freq_minutes).abs() > 1e-3
    )
    working["is_irregular_interval"] = irregular_mask
    irregular_interval_count = int(irregular_mask.sum())
    sub_expected_count = int(
        (delta_minutes.notna() & (delta_minutes < expected_freq_minutes - 1e-3)).sum()
    )
    gap_count = int(
        (delta_minutes.notna() & (delta_minutes > expected_freq_minutes + 1e-3)).sum()
    )

    # 8. Missing value handling: track missing flag; optionally interpolate short gaps
    working["is_missing_reading"] = working["consumption_kwh"].isna()
    working["is_imputed"] = False

    if impute_short_gaps and int(working["is_missing_reading"].sum()) > 0:
        before_missing = working["consumption_kwh"].isna()
        interpolated = working.groupby("consumer_id", sort=False)[
            "consumption_kwh"
        ].transform(
            lambda s: s.interpolate(
                method="linear", limit=max_impute_steps, limit_area="inside"
            )
        )
        imputed_mask = before_missing & interpolated.notna()
        working["consumption_kwh"] = interpolated
        working["is_imputed"] = imputed_mask

    imputed_count = int(working["is_imputed"].sum())
    remaining_missing_count = int(working["consumption_kwh"].isna().sum())

    # 9. Outlier inspection (PRESERVED, never deleted)
    valid_series = working["consumption_kwh"].dropna()
    outlier_summary: dict[str, Any] = {
        "outliers_removed": 0,
        "policy": "Extreme positive readings are preserved intentionally as candidate anomalies.",
    }
    if not valid_series.empty:
        q1 = float(valid_series.quantile(0.25))
        q3 = float(valid_series.quantile(0.75))
        iqr = q3 - q1
        iqr_upper = q3 + 1.5 * iqr
        p999 = float(valid_series.quantile(0.999))
        outlier_summary.update(
            {
                "iqr_upper_threshold": round(iqr_upper, 6),
                "above_iqr_upper_count": int((valid_series > iqr_upper).sum()),
                "p99_9_threshold": round(p999, 6),
                "above_p99_9_count": int((valid_series > p999).sum()),
                "max_preserved_kwh": round(float(valid_series.max()), 6),
                "zero_readings_preserved": int((valid_series == 0).sum()),
            }
        )

    # Optimize dtypes for efficient downstream storage and memory usage
    working["consumer_id"] = working["consumer_id"].astype("category")
    if "tariff_type" in working.columns:
        working["tariff_type"] = working["tariff_type"].astype("category")
    working["consumption_kwh"] = working["consumption_kwh"].astype("float32")
    working["interval_minutes"] = working["interval_minutes"].astype("float32")

    final_rows = len(working)
    report: dict[str, Any] = {
        "initial_rows": int(initial_rows),
        "final_rows": int(final_rows),
        "rows_removed_total": int(initial_rows - final_rows),
        "unique_consumers_after_cleaning": int(working["consumer_id"].nunique()),
        "date_range": {
            "min_timestamp": str(working["timestamp"].min()) if final_rows else None,
            "max_timestamp": str(working["timestamp"].max()) if final_rows else None,
        },
        "decisions": {
            "dropped_missing_consumer_id": dropped_missing_consumer,
            "dropped_invalid_timestamps": invalid_ts_count,
            "unparseable_or_null_readings_detected": invalid_numeric_count,
            "negative_readings_nullified": negative_count,
            "exact_duplicates_removed": exact_duplicates_removed,
            "conflicting_key_duplicates_removed": key_duplicates_removed,
            "expected_interval_minutes": expected_freq_minutes,
            "irregular_intervals_detected": irregular_interval_count,
            "gaps_longer_than_expected": gap_count,
            "intervals_shorter_than_expected": sub_expected_count,
            "impute_short_gaps_enabled": impute_short_gaps,
            "imputed_readings_count": imputed_count,
            "remaining_missing_readings": remaining_missing_count,
        },
        "outlier_inspection": outlier_summary,
    }

    if save_processed_path is not None:
        out_path = Path(save_processed_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if out_path.suffix.lower() == ".parquet":
            working.to_parquet(out_path, index=False)
        else:
            working.to_csv(out_path, index=False)
        logger.info("Saved cleaned dataset to %s (%d rows)", out_path, final_rows)

    return working, report


def aggregate_consumption(
    df: pd.DataFrame,
    freq: str = "D",
) -> pd.DataFrame:
    """Aggregate cleaned interval readings to hourly (``'h'``) or daily (``'D'``) level.

    Preserves reading counts, missing counts, and zero counts per bucket so
    downstream analytics can distinguish genuine low usage from sparse/missing meters.
    """
    if df.empty:
        raise ValueError("Cannot aggregate an empty DataFrame.")

    valid_freqs = {"h", "D", "W", "ME"}
    if freq not in valid_freqs:
        raise ValueError(f"Unsupported frequency '{freq}'. Choose from {sorted(valid_freqs)}.")

    temp = df.copy()
    temp["timestamp"] = pd.to_datetime(temp["timestamp"], errors="coerce")
    temp["period"] = temp["timestamp"].dt.floor(freq) if freq in {"h", "D"} else temp["timestamp"].dt.to_period(freq[0]).dt.start_time
    temp["_is_zero"] = temp["consumption_kwh"] == 0
    temp["_is_missing"] = temp["consumption_kwh"].isna()

    group_cols = ["consumer_id", "period"]
    agg_spec: dict[str, tuple[str, str]] = {
        "total_kwh": ("consumption_kwh", "sum"),
        "mean_kwh": ("consumption_kwh", "mean"),
        "std_kwh": ("consumption_kwh", "std"),
        "min_kwh": ("consumption_kwh", "min"),
        "max_kwh": ("consumption_kwh", "max"),
        "valid_readings": ("consumption_kwh", "count"),
        "missing_readings": ("_is_missing", "sum"),
        "zero_readings": ("_is_zero", "sum"),
    }
    if "tariff_type" in temp.columns:
        agg_spec["tariff_type"] = ("tariff_type", "first")

    grouped = (
        temp.groupby(group_cols, observed=True, sort=True)
        .agg(**agg_spec)
        .reset_index()
        .rename(columns={"period": "timestamp"})
    )
    grouped["std_kwh"] = grouped["std_kwh"].fillna(0.0)
    return grouped


def format_preprocessing_report_markdown(report: dict[str, Any]) -> str:
    """Render the Module B preprocessing decision log as Markdown."""
    d = report["decisions"]
    o = report["outlier_inspection"]
    lines = [
        "# GridGuard — Module B: Preprocessing & Cleaning Decision Log",
        "",
        "## 1. Row Accounting",
        f"- **Initial Raw Rows:** {report['initial_rows']:,}",
        f"- **Final Cleaned Rows:** {report['final_rows']:,}",
        f"- **Total Rows Removed:** {report['rows_removed_total']:,}",
        f"- **Unique Consumers Retained:** {report['unique_consumers_after_cleaning']:,}",
        f"- **Cleaned Date Range:** {report['date_range']['min_timestamp']} to "
        f"{report['date_range']['max_timestamp']}",
        "",
        "## 2. Cleaning Decisions Applied",
        f"- **Missing `consumer_id` rows dropped:** {d['dropped_missing_consumer_id']:,}",
        f"- **Invalid timestamp rows dropped:** {d['dropped_invalid_timestamps']:,}",
        f"- **Exact duplicate rows removed:** {d['exact_duplicates_removed']:,}",
        f"- **Conflicting `(consumer_id, timestamp)` duplicates removed:** "
        f"{d['conflicting_key_duplicates_removed']:,}",
        f"- **Negative readings (`< 0` kWh) converted to `NaN`:** "
        f"{d['negative_readings_nullified']:,}",
        f"- **Null / unparseable readings detected:** "
        f"{d['unparseable_or_null_readings_detected']:,}",
        f"- **Short-gap interpolation enabled:** `{d['impute_short_gaps_enabled']}` "
        f"(imputed: {d['imputed_readings_count']:,}, remaining `NaN`: "
        f"{d['remaining_missing_readings']:,})",
        "",
        "## 3. Timestamp Consistency Inspection",
        f"- **Expected Interval:** {d['expected_interval_minutes']} minutes",
        f"- **Irregular Intervals Detected:** {d['irregular_intervals_detected']:,}",
        f"  - Gaps longer than {d['expected_interval_minutes']} min: "
        f"{d['gaps_longer_than_expected']:,}",
        f"  - Intervals shorter than {d['expected_interval_minutes']} min: "
        f"{d['intervals_shorter_than_expected']:,}",
        "",
        "## 4. Outlier Inspection Policy",
        f"- **Policy:** {o['policy']}",
        f"- **Outliers Deleted:** {o['outliers_removed']}",
    ]
    if "iqr_upper_threshold" in o:
        lines.extend(
            [
                f"- **Global IQR Upper Fence (`Q3 + 1.5*IQR`):** {o['iqr_upper_threshold']} kWh "
                f"({o['above_iqr_upper_count']:,} readings above fence — **retained**)",
                f"- **99.9th Percentile:** {o['p99_9_threshold']} kWh "
                f"({o['above_p99_9_count']:,} readings above — **retained**)",
                f"- **Maximum Preserved Reading:** {o['max_preserved_kwh']} kWh",
                f"- **Zero-kWh Readings Preserved:** {o['zero_readings_preserved']:,}",
            ]
        )
    return "\n".join(lines) + "\n"
