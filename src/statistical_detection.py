"""Statistical anomaly detection methods (Module E) for GridGuard.

Implements three complementary statistical methods on consumer electricity
time series:
1. Causal Consumer Z-Score Method
2. Consumer-Specific Interquartile Range (IQR) Method
3. Historical Rolling Baseline Deviation Method (drops & spikes)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


STATISTICAL_METHOD_NOTES: dict[str, dict[str, str]] = {
    "zscore": {
        "formula": "z_t = (x_t - mu_past) / sigma_past",
        "concept": "Measures how many standard deviations today's usage lies from the consumer's historical mean.",
        "limitations": (
            "Assumes approximate symmetry; extreme spikes inflate mean and std "
            "(masking), and right-skewed consumption can trigger excess upper alerts."
        ),
    },
    "iqr": {
        "formula": "Lower = Q1 - k * IQR, Upper = Q3 + k * IQR (IQR = Q3 - Q1)",
        "concept": "Non-parametric quartile fence robust against extreme prior spikes.",
        "limitations": (
            "Because consumption >= 0, Q1 - 1.5*IQR is often <= 0, so IQR alone "
            "frequently misses sudden drops toward zero."
        ),
    },
    "historical_baseline": {
        "formula": "pct_dev = (x_t - rolling_14d_mean) / rolling_14d_mean * 100",
        "concept": (
            "Compares current consumption against each consumer's recent 14-day "
            "past-only rolling baseline, adapting naturally to seasonal shifts."
        ),
        "limitations": (
            "Requires sufficient prior history (>= min_history_days); legitimate "
            "vacations or appliance additions can still cause deviations."
        ),
    },
}


@dataclass(frozen=True)
class StatisticalThresholds:
    """Configurable thresholds for Module E statistical anomaly detectors."""

    zscore_threshold: float = 3.0
    iqr_multiplier: float = 1.5
    baseline_drop_pct: float = -50.0
    baseline_spike_pct: float = 150.0
    baseline_z_threshold: float = 3.0
    min_baseline_kwh_for_drop: float = 0.5
    min_history_days: int = 7


def detect_zscore_anomalies(
    df: pd.DataFrame,
    threshold: float = 3.0,
    min_history_days: int = 7,
) -> pd.DataFrame:
    """Detect anomalies using each consumer's past-only expanding Z-score.

    Requires ``hist_mean_kwh`` and ``hist_std_kwh`` (produced by
    ``feature_engineering.build_daily_features``) or computes them causally.
    """
    if threshold <= 0:
        raise ValueError("threshold must be positive.")

    out = df.copy()
    if "hist_mean_kwh" not in out.columns or "hist_std_kwh" not in out.columns:
        out = out.sort_values(["consumer_id", "timestamp"]).reset_index(drop=True)
        past = out.groupby("consumer_id", observed=True)["total_kwh"].shift(1)
        past_grp = past.groupby(out["consumer_id"], observed=True)
        out["hist_mean_kwh"] = past_grp.expanding(min_periods=1).mean().reset_index(level=0, drop=True).fillna(0.0)
        out["hist_std_kwh"] = past_grp.expanding(min_periods=2).std().reset_index(level=0, drop=True).fillna(0.0)
        out["history_days"] = out.groupby("consumer_id", observed=True).cumcount()

    has_hist = out.get("history_days", pd.Series(min_history_days, index=out.index)) >= min_history_days
    std_safe = np.maximum(out["hist_std_kwh"].astype(float), 0.1)
    z_vals = np.where(
        has_hist,
        (out["total_kwh"].astype(float) - out["hist_mean_kwh"].astype(float)) / std_safe,
        0.0,
    )
    out["stat_zscore"] = z_vals
    out["zscore_anomaly"] = has_hist & (np.abs(z_vals) >= threshold)
    return out


def detect_iqr_anomalies(
    df: pd.DataFrame,
    multiplier: float = 1.5,
    min_history_days: int = 7,
) -> pd.DataFrame:
    """Detect consumer-level IQR anomalies using causal expanding quartiles.

    Uses shifted expanding Q1 and Q3 per consumer (up to t-1) so future spikes
    never alter today's IQR fences.
    """
    if multiplier <= 0:
        raise ValueError("multiplier must be positive.")

    out = df.sort_values(["consumer_id", "timestamp"]).reset_index(drop=True).copy()
    has_hist = out.get("history_days", out.groupby("consumer_id", observed=True).cumcount()) >= min_history_days

    past = out.groupby("consumer_id", observed=True)["total_kwh"].shift(1)
    past_grp = past.groupby(out["consumer_id"], observed=True)

    q1 = past_grp.expanding(min_periods=4).quantile(0.25).reset_index(level=0, drop=True)
    q3 = past_grp.expanding(min_periods=4).quantile(0.75).reset_index(level=0, drop=True)
    iqr = (q3 - q1).fillna(0.0)

    # Keep a small positive floor on IQR so near-constant meters do not flag tiny noise
    effective_iqr = np.maximum(iqr, 0.05)
    lower = np.maximum(0.0, q1.fillna(0.0) - multiplier * effective_iqr)
    upper = q3.fillna(0.0) + multiplier * effective_iqr

    vals = out["total_kwh"].astype(float)
    out["iqr_lower_bound"] = lower
    out["iqr_upper_bound"] = upper
    out["iqr_anomaly"] = has_hist & ((vals > upper) | ((q1.fillna(0.0) > 0.5) & (vals < lower)))
    return out


def detect_baseline_deviation_anomalies(
    df: pd.DataFrame,
    drop_pct_threshold: float = -50.0,
    spike_pct_threshold: float = 150.0,
    rolling_z_threshold: float = 3.0,
    min_baseline_kwh_for_drop: float = 0.5,
    min_history_days: int = 7,
) -> pd.DataFrame:
    """Detect sudden drops and spikes against each consumer's 14-day rolling baseline."""
    out = df.copy()
    if "rolling_14d_mean" not in out.columns or "pct_dev_rolling_14d" not in out.columns:
        raise ValueError(
            "DataFrame must contain 'rolling_14d_mean' and 'pct_dev_rolling_14d'. "
            "Run feature_engineering.build_daily_features() first."
        )

    has_hist = out.get("history_days", pd.Series(min_history_days, index=out.index)) >= min_history_days
    baseline = out["rolling_14d_mean"].astype(float)
    pct_dev = out["pct_dev_rolling_14d"].astype(float)
    roll_z = out["rolling_14d_zscore"].astype(float)

    is_drop = has_hist & (baseline >= min_baseline_kwh_for_drop) & (
        (pct_dev <= drop_pct_threshold) | (roll_z <= -rolling_z_threshold)
    )
    is_spike = has_hist & (baseline > 0.1) & (
        (pct_dev >= spike_pct_threshold) | (roll_z >= rolling_z_threshold)
    )

    out["baseline_drop_anomaly"] = is_drop
    out["baseline_spike_anomaly"] = is_spike
    out["baseline_anomaly"] = is_drop | is_spike
    out["baseline_direction"] = np.select(
        [is_drop, is_spike], ["drop", "spike"], default="normal"
    )
    return out


def run_statistical_detection(
    df_features: pd.DataFrame,
    thresholds: StatisticalThresholds | None = None,
) -> pd.DataFrame:
    """Run all three statistical anomaly detectors and return unified annotations."""
    if df_features.empty:
        raise ValueError("df_features cannot be empty.")

    cfg = thresholds or StatisticalThresholds()
    res = detect_zscore_anomalies(
        df_features,
        threshold=cfg.zscore_threshold,
        min_history_days=cfg.min_history_days,
    )
    res = detect_iqr_anomalies(
        res,
        multiplier=cfg.iqr_multiplier,
        min_history_days=cfg.min_history_days,
    )
    res = detect_baseline_deviation_anomalies(
        res,
        drop_pct_threshold=cfg.baseline_drop_pct,
        spike_pct_threshold=cfg.baseline_spike_pct,
        rolling_z_threshold=cfg.baseline_z_threshold,
        min_baseline_kwh_for_drop=cfg.min_baseline_kwh_for_drop,
        min_history_days=cfg.min_history_days,
    )

    res["stat_votes"] = (
        res["zscore_anomaly"].astype(int)
        + res["iqr_anomaly"].astype(int)
        + res["baseline_anomaly"].astype(int)
    )
    return res


def summarize_statistical_detections(df_stat: pd.DataFrame) -> dict[str, Any]:
    """Summarize detection counts and rates across the three statistical methods."""
    total = len(df_stat)
    eligible = int(df_stat.get("has_sufficient_history", pd.Series(True, index=df_stat.index)).sum())
    summary: dict[str, Any] = {
        "total_records": total,
        "eligible_records_with_history": eligible,
    }
    for name, col in [
        ("zscore", "zscore_anomaly"),
        ("iqr", "iqr_anomaly"),
        ("baseline", "baseline_anomaly"),
        ("baseline_drop", "baseline_drop_anomaly"),
        ("baseline_spike", "baseline_spike_anomaly"),
    ]:
        count = int(df_stat[col].sum())
        summary[f"{name}_flagged_count"] = count
        summary[f"{name}_flagged_pct"] = round((count / eligible) * 100.0, 3) if eligible else 0.0
    summary["any_stat_flagged_count"] = int((df_stat["stat_votes"] >= 1).sum())
    summary["all_three_stat_agree_count"] = int((df_stat["stat_votes"] == 3).sum())
    return summary
