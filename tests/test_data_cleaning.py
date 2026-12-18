"""Unit tests for src/data_cleaning.py."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data_cleaning import (
    aggregate_consumption,
    clean_consumption_data,
    format_preprocessing_report_markdown,
)


def test_clean_consumption_preserves_extremes_and_flags_negatives() -> None:
    raw = pd.DataFrame(
        {
            "LCLid": ["C2", "C1", "C1", "C1", "C1", "C1"],
            "DateTime": [
                "2013-01-01 00:00:00",
                "2013-01-01 01:00:00",
                "2013-01-01 00:00:00",
                "2013-01-01 00:00:00",  # exact duplicate
                "2013-01-01 00:30:00",
                "bad-date",
            ],
            "KWH/hh (per half hour) ": [
                "19.5",  # extreme outlier must be preserved
                "-0.4",  # invalid negative must become NaN
                "0.2",
                "0.2",
                "Null",
                "0.1",
            ],
        }
    )

    cleaned, report = clean_consumption_data(raw, expected_freq_minutes=30.0)

    assert report["decisions"]["dropped_invalid_timestamps"] == 1
    assert report["decisions"]["exact_duplicates_removed"] == 1
    assert report["decisions"]["negative_readings_nullified"] == 1
    assert report["outlier_inspection"]["outliers_removed"] == 0
    assert float(cleaned["consumption_kwh"].max()) == pytest.approx(19.5, rel=1e-5)

    # Sorted by consumer_id, timestamp ascending
    c1_rows = cleaned[cleaned["consumer_id"] == "C1"].reset_index(drop=True)
    assert list(c1_rows["timestamp"].dt.strftime("%H:%M")) == ["00:00", "00:30", "01:00"]
    assert pd.isna(c1_rows.loc[1, "consumption_kwh"])
    assert pd.isna(c1_rows.loc[2, "consumption_kwh"])


def test_clean_consumption_detects_irregular_gaps_and_imputes_short_gaps() -> None:
    raw = pd.DataFrame(
        {
            "LCLid": ["C1"] * 5,
            "DateTime": [
                "2013-01-01 00:00:00",
                "2013-01-01 00:30:00",
                "2013-01-01 01:00:00",
                "2013-01-01 01:30:00",
                "2013-01-01 03:00:00",  # 90-min gap (irregular)
            ],
            "KWH/hh (per half hour) ": [1.0, np.nan, 3.0, 4.0, 5.0],
        }
    )

    cleaned, report = clean_consumption_data(
        raw, expected_freq_minutes=30.0, impute_short_gaps=True, max_impute_steps=1
    )

    assert report["decisions"]["irregular_intervals_detected"] == 1
    assert report["decisions"]["gaps_longer_than_expected"] == 1
    assert report["decisions"]["imputed_readings_count"] == 1
    assert bool(cleaned.loc[1, "is_imputed"]) is True
    assert float(cleaned.loc[1, "consumption_kwh"]) == pytest.approx(2.0, rel=1e-5)
    assert bool(cleaned.loc[4, "is_irregular_interval"]) is True


def test_clean_consumption_resolves_key_duplicate_preferring_valid_value(tmp_path: Path) -> None:
    raw = pd.DataFrame(
        {
            "LCLid": ["C1", "C1"],
            "DateTime": ["2013-01-01 00:00:00", "2013-01-01 00:00:00"],
            "KWH/hh (per half hour) ": ["Null", "0.45"],
        }
    )
    out_file = tmp_path / "cleaned.parquet"
    cleaned, report = clean_consumption_data(raw, save_processed_path=out_file)

    assert len(cleaned) == 1
    assert float(cleaned["consumption_kwh"].iloc[0]) == pytest.approx(0.45, rel=1e-5)
    assert report["decisions"]["conflicting_key_duplicates_removed"] == 1
    assert out_file.exists()

    md = format_preprocessing_report_markdown(report)
    assert "Preprocessing & Cleaning Decision Log" in md


def test_aggregate_consumption_daily_and_hourly() -> None:
    raw = pd.DataFrame(
        {
            "LCLid": ["C1", "C1", "C1", "C1"],
            "DateTime": [
                "2013-01-01 00:00:00",
                "2013-01-01 00:30:00",
                "2013-01-01 01:00:00",
                "2013-01-01 01:30:00",
            ],
            "KWH/hh (per half hour) ": [0.5, 0.0, 0.25, "Null"],
        }
    )
    cleaned, _ = clean_consumption_data(raw)

    hourly = aggregate_consumption(cleaned, freq="h")
    assert len(hourly) == 2
    assert float(hourly.loc[0, "total_kwh"]) == pytest.approx(0.5, rel=1e-5)
    assert int(hourly.loc[0, "zero_readings"]) == 1
    assert int(hourly.loc[1, "missing_readings"]) == 1

    daily = aggregate_consumption(cleaned, freq="D")
    assert len(daily) == 1
    assert float(daily.loc[0, "total_kwh"]) == pytest.approx(0.75, rel=1e-5)
    assert int(daily.loc[0, "valid_readings"]) == 3
