"""Leakage-free feature engineering utilities (Module D) for GridGuard.

All historical baselines, rolling statistics, lag comparisons, and behavioral
counters are computed strictly from *past* observations (using ``shift(1)``
within each ``consumer_id`` group) so future readings never leak into current
anomaly scoring.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

MONTH_TO_SEASON: dict[int, str] = {
    12: "Winter",
    1: "Winter",
    2: "Winter",
    3: "Spring",
    4: "Spring",
    5: "Spring",
    6: "Summer",
    7: "Summer",
    8: "Summer",
    9: "Autumn",
    10: "Autumn",
    11: "Autumn",
}

FEATURE_DOCUMENTATION: dict[str, str] = {
    "prev_1d_kwh": "Previous day's total consumption (kWh); detects abrupt day-to-day drops or jumps.",
    "prev_7d_kwh": "Same-weekday consumption 7 days earlier; controls for weekly routine cycles.",
    "hist_mean_kwh": "Past-only expanding mean consumption up to t-1; long-run consumer baseline.",
    "hist_median_kwh": "Past-only expanding median up to t-1; robust against prior spikes.",
    "hist_min_kwh": "Past-only minimum consumption up to t-1.",
    "hist_max_kwh": "Past-only maximum consumption up to t-1.",
    "hist_std_kwh": "Past-only expanding standard deviation up to t-1.",
    "hist_var_kwh": "Past-only expanding variance up to t-1.",
    "rolling_7d_mean": "Past 7-day rolling mean (shifted by 1 day); short-term behavioral baseline.",
    "rolling_7d_std": "Past 7-day rolling std dev (shifted by 1 day).",
    "rolling_14d_mean": "Past 14-day rolling mean (shifted by 1 day); adapts smoothly to seasonal shifts.",
    "rolling_14d_std": "Past 14-day rolling std dev (shifted by 1 day).",
    "rolling_30d_mean": "Past 30-day rolling mean (shifted by 1 day); monthly baseline.",
    "pct_change_1d": "Percentage change from prev_1d_kwh; highlights sudden drops or surges.",
    "dev_from_hist_mean": "Current consumption minus past expanding mean (kWh).",
    "dev_from_rolling_14d": "Current consumption minus past 14-day rolling mean (kWh).",
    "pct_dev_rolling_14d": "Percentage deviation relative to past 14-day rolling mean.",
    "rolling_14d_zscore": "Causal Z-score of today's consumption against past 14-day mean & std.",
    "day": "Day of month (1-31).",
    "week": "ISO calendar week of year (1-53).",
    "month": "Month of year (1-12).",
    "day_of_week": "Day of week (0=Monday .. 6=Sunday).",
    "is_weekend": "Binary indicator (1 for Saturday/Sunday, 0 otherwise).",
    "season": "Meteorological season (Winter, Spring, Summer, Autumn).",
    "rolling_14d_drop_count": "Past-only count (t-14..t-1) of sudden drop days (<= -50% vs rolling baseline).",
    "rolling_14d_spike_count": "Past-only count (t-14..t-1) of sudden spike days (>= +150% vs rolling baseline).",
    "hist_unusual_count": "Cumulative past count of sudden drop/spike days up to t-1.",
    "consecutive_zero_days": "Consecutive near-zero consumption days up to current day (<= 0.05 kWh/day).",
    "consecutive_unusual_days": "Consecutive unusual drop/spike days observed in past window.",
    "rolling_14d_cv": "Past 14-day Coefficient of Variation (rolling_14d_std / rolling_14d_mean).",
    "irregularity_score": "Composite causal irregularity index combining recent CV and baseline deviation.",
}

ML_FEATURE_COLUMNS: list[str] = [
    "total_kwh",
    "mean_kwh",
    "std_kwh",
    "max_kwh",
    "zero_readings",
    "rolling_7d_mean",
    "rolling_14d_mean",
    "rolling_14d_std",
    "rolling_30d_mean",
    "pct_change_1d",
    "dev_from_rolling_14d",
    "pct_dev_rolling_14d",
    "rolling_14d_zscore",
    "rolling_14d_drop_count",
    "rolling_14d_spike_count",
    "consecutive_zero_days",
    "rolling_14d_cv",
    "irregularity_score",
    "day_of_week",
    "is_weekend",
    "month",
]


def add_time_features(
    df: pd.DataFrame,
    timestamp_col: str = "timestamp",
    include_hour: bool | None = None,
) -> pd.DataFrame:
    """Add calendar and seasonal features supported by the dataset timestamps."""
    out = df.copy()
    ts = pd.to_datetime(out[timestamp_col])
    out["day"] = ts.dt.day.astype("int16")
    out["week"] = ts.dt.isocalendar().week.astype("int16")
    out["month"] = ts.dt.month.astype("int16")
    out["day_of_week"] = ts.dt.dayofweek.astype("int16")
    out["is_weekend"] = (ts.dt.dayofweek >= 5).astype("int8")
    out["season"] = out["month"].map(MONTH_TO_SEASON).astype("category")

    if include_hour is None:
        include_hour = bool((ts.dt.hour != 0).any() or (ts.dt.minute != 0).any())
    if include_hour:
        out["hour"] = ts.dt.hour.astype("int16")
    return out


def _consecutive_true_streak(series: pd.Series) -> pd.Series:
    """Compute causal running streak length of True values within one consumer."""
    arr = series.to_numpy(dtype=bool)
    streaks = np.zeros(len(arr), dtype=np.int32)
    count = 0
    for idx, flag in enumerate(arr):
        count = count + 1 if flag else 0
        streaks[idx] = count
    return pd.Series(streaks, index=series.index)


def build_daily_features(
    daily_df: pd.DataFrame,
    min_history_days: int = 7,
    save_path: str | Path | None = None,
) -> pd.DataFrame:
    """Engineer leakage-free consumption, temporal, and behavioral features.

    Expects a daily aggregated table with ``consumer_id``, ``timestamp``, and
    ``total_kwh`` (plus optional ``mean_kwh``, ``std_kwh``, ``max_kwh``,
    ``valid_readings``, ``zero_readings``). Every rolling and expanding baseline
    uses ``shift(1)`` within ``consumer_id`` so future readings are never used.
    """
    if daily_df.empty:
        raise ValueError("daily_df cannot be empty.")

    required = {"consumer_id", "timestamp", "total_kwh"}
    missing = required - set(daily_df.columns)
    if missing:
        raise ValueError(f"Missing required columns in daily_df: {sorted(missing)}")

    df = daily_df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["total_kwh"] = df["total_kwh"].astype(float)
    for col in ("mean_kwh", "std_kwh", "min_kwh", "max_kwh"):
        if col in df.columns:
            df[col] = df[col].astype(float)
        else:
            df[col] = df["total_kwh"]
    if "zero_readings" not in df.columns:
        df["zero_readings"] = (df["total_kwh"] <= 1e-6).astype(int)
    if "valid_readings" not in df.columns:
        df["valid_readings"] = 48

    df = df.sort_values(["consumer_id", "timestamp"], kind="mergesort").reset_index(drop=True)
    df = add_time_features(df, timestamp_col="timestamp", include_hour=False)

    grouped = df.groupby("consumer_id", observed=True, sort=False)
    df["history_days"] = grouped.cumcount()
    df["has_sufficient_history"] = df["history_days"] >= min_history_days

    # Lagged past consumption (strictly causal)
    df["prev_1d_kwh"] = grouped["total_kwh"].shift(1)
    df["prev_7d_kwh"] = grouped["total_kwh"].shift(7)

    # Past-only shifted series for expanding and rolling calculations
    past_kwh = grouped["total_kwh"].shift(1)
    past_grouped = past_kwh.groupby(df["consumer_id"], observed=True, sort=False)

    df["hist_mean_kwh"] = past_grouped.expanding(min_periods=1).mean().reset_index(level=0, drop=True)
    df["hist_median_kwh"] = past_grouped.expanding(min_periods=1).median().reset_index(level=0, drop=True)
    df["hist_min_kwh"] = past_grouped.expanding(min_periods=1).min().reset_index(level=0, drop=True)
    df["hist_max_kwh"] = past_grouped.expanding(min_periods=1).max().reset_index(level=0, drop=True)
    df["hist_std_kwh"] = past_grouped.expanding(min_periods=2).std().reset_index(level=0, drop=True).fillna(0.0)
    df["hist_var_kwh"] = df["hist_std_kwh"] ** 2

    df["rolling_7d_mean"] = past_grouped.rolling(7, min_periods=1).mean().reset_index(level=0, drop=True)
    df["rolling_7d_std"] = past_grouped.rolling(7, min_periods=2).std().reset_index(level=0, drop=True).fillna(0.0)
    df["rolling_14d_mean"] = past_grouped.rolling(14, min_periods=1).mean().reset_index(level=0, drop=True)
    df["rolling_14d_std"] = past_grouped.rolling(14, min_periods=2).std().reset_index(level=0, drop=True).fillna(0.0)
    df["rolling_30d_mean"] = past_grouped.rolling(30, min_periods=1).mean().reset_index(level=0, drop=True)

    # Percentage change and baseline deviations (using past-only denominators)
    eps = 0.05
    df["pct_change_1d"] = np.where(
        df["prev_1d_kwh"].notna(),
        ((df["total_kwh"] - df["prev_1d_kwh"]) / np.maximum(df["prev_1d_kwh"], eps)) * 100.0,
        0.0,
    )
    df["dev_from_hist_mean"] = np.where(
        df["hist_mean_kwh"].notna(), df["total_kwh"] - df["hist_mean_kwh"], 0.0
    )
    df["dev_from_rolling_14d"] = np.where(
        df["rolling_14d_mean"].notna(), df["total_kwh"] - df["rolling_14d_mean"], 0.0
    )
    df["pct_dev_rolling_14d"] = np.where(
        df["rolling_14d_mean"].notna(),
        (df["dev_from_rolling_14d"] / np.maximum(df["rolling_14d_mean"], eps)) * 100.0,
        0.0,
    )
    df["rolling_14d_zscore"] = np.where(
        df["rolling_14d_mean"].notna(),
        df["dev_from_rolling_14d"] / np.maximum(df["rolling_14d_std"], 0.1),
        0.0,
    )

    # Past-only behavioral flags (computed on t-1 shifted anomalies so today never leaks)
    raw_drop_flag = (df["rolling_14d_mean"] > 0.5) & (df["pct_dev_rolling_14d"] <= -50.0)
    raw_spike_flag = (df["rolling_14d_mean"] > 0.1) & (df["pct_dev_rolling_14d"] >= 150.0)
    raw_unusual_flag = raw_drop_flag | raw_spike_flag

    past_drop = raw_drop_flag.groupby(df["consumer_id"], observed=True).shift(1, fill_value=False).astype(float)
    past_spike = raw_spike_flag.groupby(df["consumer_id"], observed=True).shift(1, fill_value=False).astype(float)
    past_unusual = raw_unusual_flag.groupby(df["consumer_id"], observed=True).shift(1, fill_value=False)

    df["rolling_14d_drop_count"] = (
        past_drop.groupby(df["consumer_id"], observed=True)
        .rolling(14, min_periods=1)
        .sum()
        .reset_index(level=0, drop=True)
        .astype("int16")
    )
    df["rolling_14d_spike_count"] = (
        past_spike.groupby(df["consumer_id"], observed=True)
        .rolling(14, min_periods=1)
        .sum()
        .reset_index(level=0, drop=True)
        .astype("int16")
    )
    df["hist_unusual_count"] = (
        past_unusual.astype("int32")
        .groupby(df["consumer_id"], observed=True)
        .cumsum()
    )

    near_zero_flag = df["total_kwh"] <= 0.05
    df["consecutive_zero_days"] = near_zero_flag.groupby(
        df["consumer_id"], observed=True, group_keys=False
    ).apply(_consecutive_true_streak)
    df["consecutive_unusual_days"] = past_unusual.groupby(
        df["consumer_id"], observed=True, group_keys=False
    ).apply(_consecutive_true_streak)

    df["rolling_14d_cv"] = np.where(
        df["rolling_14d_mean"].notna(),
        df["rolling_14d_std"] / np.maximum(df["rolling_14d_mean"], eps),
        0.0,
    )
    df["irregularity_score"] = (
        0.5 * np.abs(df["rolling_14d_zscore"]).clip(upper=10.0)
        + 0.3 * df["rolling_14d_cv"].clip(upper=5.0)
        + 0.2 * (df["rolling_14d_drop_count"] + df["rolling_14d_spike_count"]).clip(upper=10)
    )

    # First day of each consumer has NaN for shifted baselines; fill baseline stats cleanly with 0 for ML compatibility
    fill_zero_cols = [
        "prev_1d_kwh",
        "prev_7d_kwh",
        "hist_mean_kwh",
        "hist_median_kwh",
        "hist_min_kwh",
        "hist_max_kwh",
        "rolling_7d_mean",
        "rolling_14d_mean",
        "rolling_30d_mean",
    ]
    for col in fill_zero_cols:
        df[col] = df[col].fillna(0.0)

    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if out_path.suffix.lower() == ".parquet":
            df.to_parquet(out_path, index=False)
        else:
            df.to_csv(out_path, index=False)
        logger.info("Saved engineered features (%d rows x %d cols) to %s", len(df), df.shape[1], out_path)

    return df
