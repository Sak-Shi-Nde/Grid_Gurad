"""Unit tests for src/feature_engineering.py, including strict data-leakage checks."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.feature_engineering import (
    FEATURE_DOCUMENTATION,
    ML_FEATURE_COLUMNS,
    add_time_features,
    build_daily_features,
)


def _make_daily(n_days: int = 30) -> pd.DataFrame:
    dates = pd.date_range("2013-01-01", periods=n_days, freq="D")
    return pd.DataFrame(
        {
            "consumer_id": ["C1"] * n_days + ["C2"] * n_days,
            "timestamp": list(dates) + list(dates),
            "total_kwh": [10.0 + (i % 3) for i in range(n_days)]
            + [25.0 + (i % 4) for i in range(n_days)],
        }
    )


def test_build_daily_features_has_no_future_data_leakage() -> None:
    base_df = _make_daily(30)
    mutated_df = base_df.copy()
    # Mutate day index 20 of C1 to an extreme value
    mutated_df.loc[20, "total_kwh"] = 999.0

    feat_base = build_daily_features(base_df)
    feat_mut = build_daily_features(mutated_df)

    # Rows 0..19 for C1 must be completely identical
    c1_base_pre = feat_base[feat_base["consumer_id"] == "C1"].iloc[:20].reset_index(drop=True)
    c1_mut_pre = feat_mut[feat_mut["consumer_id"] == "C1"].iloc[:20].reset_index(drop=True)
    pd.testing.assert_frame_equal(c1_base_pre, c1_mut_pre)

    # Even ON day 20 itself, past-only baselines must NOT be contaminated by day 20's 999.0
    baseline_cols = [
        "prev_1d_kwh",
        "prev_7d_kwh",
        "hist_mean_kwh",
        "hist_median_kwh",
        "hist_std_kwh",
        "rolling_7d_mean",
        "rolling_14d_mean",
        "rolling_14d_std",
        "rolling_30d_mean",
        "rolling_14d_drop_count",
        "rolling_14d_spike_count",
        "hist_unusual_count",
    ]
    for col in baseline_cols:
        assert feat_base.loc[20, col] == pytest.approx(feat_mut.loc[20, col], rel=1e-9)

    # C2 must be completely unaffected by C1's mutation
    c2_base = feat_base[feat_base["consumer_id"] == "C2"].reset_index(drop=True)
    c2_mut = feat_mut[feat_mut["consumer_id"] == "C2"].reset_index(drop=True)
    pd.testing.assert_frame_equal(c2_base, c2_mut)


def test_ml_feature_columns_present_and_finite() -> None:
    df = _make_daily(25)
    feats = build_daily_features(df)

    for col in ML_FEATURE_COLUMNS:
        assert col in feats.columns
        assert not feats[col].isna().any(), f"Found NaN in {col}"
        assert np.isfinite(feats[col].to_numpy(dtype=float)).all(), f"Non-finite in {col}"

    assert len(FEATURE_DOCUMENTATION) >= 25


def test_add_time_features_detects_subdaily_hour() -> None:
    daily = pd.DataFrame({"timestamp": ["2013-01-05", "2013-01-06"]})
    hourly = pd.DataFrame({"timestamp": ["2013-01-05 14:30:00", "2013-01-06 08:00:00"]})

    d_out = add_time_features(daily)
    h_out = add_time_features(hourly)

    assert "hour" not in d_out.columns
    assert "hour" in h_out.columns
    assert list(h_out["hour"]) == [14, 8]
    assert list(d_out["is_weekend"]) == [1, 1]  # Sat, Sun
