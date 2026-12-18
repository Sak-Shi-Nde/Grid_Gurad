"""Unit tests for src/data_loader.py."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.data_loader import (
    discover_raw_files,
    format_data_quality_report_markdown,
    generate_data_quality_report,
    load_raw_consumption_csv,
    load_raw_directory,
    standardize_schema,
)


def test_standardize_schema_handles_lcl_columns_and_whitespace() -> None:
    raw = pd.DataFrame(
        {
            "LCLid": [" MAC000001 ", "MAC000002"],
            "stdorToU": [" Std ", "ToU"],
            "DateTime": ["2013-01-01 00:00:00", "2013-01-01 00:30:00"],
            "KWH/hh (per half hour) ": ["0.123", "Null"],
        }
    )
    out = standardize_schema(raw)
    assert list(out.columns) == [
        "consumer_id",
        "tariff_type",
        "timestamp",
        "consumption_kwh",
    ]
    assert out["consumer_id"].iloc[0] == "MAC000001"
    assert out["tariff_type"].iloc[0] == "Std"


def test_standardize_schema_raises_on_missing_required_column() -> None:
    bad = pd.DataFrame({"LCLid": ["A"], "DateTime": ["2013-01-01"]})
    with pytest.raises(ValueError, match="Missing required column"):
        standardize_schema(bad)


def test_standardize_schema_raises_on_empty_dataframe() -> None:
    empty = pd.DataFrame(columns=["LCLid", "DateTime", "KWH/hh (per half hour) "])
    with pytest.raises(ValueError, match="empty"):
        standardize_schema(empty)


def test_generate_data_quality_report_detects_sentinels_negatives_and_dups() -> None:
    df = pd.DataFrame(
        {
            "LCLid": ["C1", "C1", "C1", "C2", "C2"],
            "DateTime": [
                "2013-01-01 00:00:00",
                "2013-01-01 00:00:00",  # exact duplicate
                "2013-01-01 00:30:00",
                "2013-01-01 00:00:00",
                "bad-timestamp",
            ],
            "KWH/hh (per half hour) ": ["0.5", "0.5", "Null", "-0.2", "0.0"],
        }
    )
    report = generate_data_quality_report(df)

    assert report["row_count"] == 5
    assert report["unique_consumers"] == 2
    assert report["date_range"]["invalid_timestamps"] == 1
    assert report["duplicates"]["exact_duplicate_rows"] == 1
    assert report["duplicates"]["duplicate_consumer_timestamp_keys"] == 1
    assert report["reading_validity"]["sentinel_null_strings"] == 1
    assert report["reading_validity"]["negative_readings"] == 1
    assert report["reading_validity"]["zero_readings"] == 1
    assert report["missing_values"]["consumption_kwh"]["missing_count"] == 1

    md = format_data_quality_report_markdown(report)
    assert "Data Quality Report" in md
    assert "**Total Rows:** 5" in md
    assert "| `consumer_id` |" in md


def test_discover_and_load_raw_directory_samples_by_consumer(tmp_path: Path) -> None:
    for idx, cid in enumerate(["C1", "C2", "C3"]):
        sub = pd.DataFrame(
            {
                "LCLid": [cid, cid],
                "DateTime": ["2013-01-01 00:00:00", "2013-01-01 00:30:00"],
                "KWH/hh (per half hour) ": [0.1 * (idx + 1), 0.2 * (idx + 1)],
            }
        )
        sub.to_csv(tmp_path / f"LCL-part_{idx}.csv", index=False)

    files = discover_raw_files(tmp_path)
    assert len(files) == 3

    loaded_one = load_raw_consumption_csv(files[0], nrows=1)
    assert len(loaded_one) == 1

    sampled = load_raw_directory(tmp_path, sample_consumers=2, random_state=7)
    assert sampled["consumer_id"].nunique() == 2
    assert len(sampled) == 4
