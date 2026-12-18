"""Unit tests for src/exploratory_analysis.py."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.data_cleaning import aggregate_consumption, clean_consumption_data
from src.exploratory_analysis import (
    build_plotly_daily_trend,
    build_plotly_distribution,
    build_plotly_hourly_profile,
    build_plotly_monthly_trend,
    compute_consumer_summary,
    compute_temporal_profiles,
    save_static_eda_suite,
)


def _sample_cleaned_and_daily() -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(42)
    timestamps = pd.date_range("2013-01-01", "2013-04-10", freq="30min")
    rows = []
    for cid, scale in [("C1", 0.2), ("C2", 0.5), ("C3", 1.1)]:
        vals = np.maximum(0.0, rng.normal(loc=scale, scale=scale * 0.3, size=len(timestamps)))
        if cid == "C2":
            vals[50:98] = 0.0  # sudden drop day
            vals[200:248] = 3.5  # sudden spike day
        rows.append(
            pd.DataFrame(
                {
                    "LCLid": cid,
                    "stdorToU": "Std" if cid != "C3" else "ToU",
                    "DateTime": timestamps,
                    "KWH/hh (per half hour) ": vals,
                }
            )
        )
    raw = pd.concat(rows, ignore_index=True)
    cleaned, _ = clean_consumption_data(raw)
    daily = aggregate_consumption(cleaned, freq="D")
    return cleaned, daily


def test_compute_consumer_summary_and_temporal_profiles() -> None:
    cleaned, daily = _sample_cleaned_and_daily()
    summary = compute_consumer_summary(daily)

    assert len(summary) == 3
    assert {"cv", "repeated_spike_days", "repeated_drop_days", "zero_reading_pct"} <= set(summary.columns)

    profiles = compute_temporal_profiles(cleaned, daily)
    assert set(profiles.keys()) == {
        "daily_trend",
        "weekly_profile",
        "monthly_trend",
        "seasonal_profile",
        "hourly_profile",
        "sudden_changes",
        "correlation_matrix",
    }
    assert len(profiles["hourly_profile"]) == 48  # 24 hours x 2 day types

    # Verify Plotly builders return figures cleanly
    assert len(build_plotly_daily_trend(profiles["daily_trend"]).data) == 2
    assert len(build_plotly_hourly_profile(profiles["hourly_profile"]).data) == 2
    assert len(build_plotly_monthly_trend(profiles["monthly_trend"]).data) == 1
    assert len(build_plotly_distribution(daily).data) == 1


def test_save_static_eda_suite_creates_all_12_figures(tmp_path: Path) -> None:
    cleaned, daily = _sample_cleaned_and_daily()
    stats = save_static_eda_suite(cleaned, daily, output_dir=tmp_path)

    assert stats["figures_saved"] == 12
    pngs = sorted(tmp_path.glob("*.png"))
    assert len(pngs) == 12
