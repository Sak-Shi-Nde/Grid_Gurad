"""Transparent anomaly investigation risk scoring (Module H) for GridGuard.

IMPORTANT: The GridGuard Risk Score (0-100) is an *investigation-priority
heuristic* designed to rank records for human field verification. It is NOT
a probability of electricity theft.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

SCORING_METHODOLOGY_NOTE = (
    "GridGuard Investigation Priority Score (0-100) is a configurable heuristic "
    "combining baseline deviation magnitude, repeated unusual events, sudden/sustained "
    "consumption drops, independent detector consensus, and duration. It is NOT a "
    "probability of electricity theft; flagged records require physical or customer "
    "verification."
)

RISK_PRIORITY_ORDER = [
    "High priority",
    "Medium priority",
    "Low priority",
    "Normal",
    "Insufficient data",
]


@dataclass(frozen=True)
class RiskScoringConfig:
    """Configurable component weights (summing to 100) and priority cutoffs."""

    weight_deviation_magnitude: float = 25.0
    weight_repeated_unusual: float = 20.0
    weight_sudden_sustained_drop: float = 25.0
    weight_method_agreement: float = 20.0
    weight_abnormal_duration: float = 10.0

    low_threshold: float = 25.0
    medium_threshold: float = 50.0
    high_threshold: float = 75.0

    def validate(self) -> None:
        total_w = (
            self.weight_deviation_magnitude
            + self.weight_repeated_unusual
            + self.weight_sudden_sustained_drop
            + self.weight_method_agreement
            + self.weight_abnormal_duration
        )
        if not np.isclose(total_w, 100.0, atol=1e-3):
            raise ValueError(f"Risk weights must sum to 100.0 (got {total_w}).")
        if not (0 < self.low_threshold < self.medium_threshold < self.high_threshold <= 100):
            raise ValueError("Thresholds must satisfy 0 < low < medium < high <= 100.")


def _collect_flagged_methods(row: pd.Series) -> str:
    """List human-readable detector names that flagged a row."""
    mapping = [
        ("zscore_anomaly", "Z-Score"),
        ("iqr_anomaly", "IQR"),
        ("baseline_anomaly", "Rolling Baseline"),
        ("iforest_anomaly", "Isolation Forest"),
        ("lof_anomaly", "Local Outlier Factor"),
        ("ocsvm_anomaly", "One-Class SVM"),
    ]
    names = [label for col, label in mapping if bool(row.get(col, False))]
    return ", ".join(names) if names else "None"


def _build_explanation_row(row: pd.Series) -> str:
    """Generate an interpretable plain-English reason for a record's priority."""
    if row["risk_priority"] == "Insufficient data":
        return (
            f"Insufficient historical context ({int(row.get('history_days', 0))} prior days); "
            "deferred until baseline stabilizes."
        )
    if row["risk_priority"] == "Normal":
        return "Consumption aligns with historical baseline; no anomalous signatures flagged."

    reasons: list[str] = []
    pct_dev = float(row.get("pct_dev_rolling_14d", 0.0))
    baseline = float(row.get("rolling_14d_mean", 0.0))
    actual = float(row.get("total_kwh", 0.0))

    if pct_dev <= -50.0 and baseline >= 0.5:
        reasons.append(
            f"sudden drop of {abs(pct_dev):.1f}% vs 14-day baseline ({actual:.2f} vs {baseline:.2f} kWh)"
        )
    elif pct_dev >= 100.0 and baseline > 0.1:
        reasons.append(
            f"sharp surge of +{pct_dev:.1f}% vs 14-day baseline ({actual:.2f} vs {baseline:.2f} kWh)"
        )

    consec_zero = int(row.get("consecutive_zero_days", 0))
    if consec_zero >= 2:
        reasons.append(f"{consec_zero} consecutive near-zero day(s)")

    repeats = int(row.get("rolling_14d_drop_count", 0)) + int(row.get("rolling_14d_spike_count", 0))
    if repeats >= 2:
        reasons.append(f"{repeats} repeated unusual day(s) in past 14 days")

    votes = int(row.get("total_method_votes", 0))
    if votes > 0:
        reasons.append(f"flagged by {votes}/6 detectors ({row['flagged_by']})")

    if not reasons:
        reasons.append("elevated multivariate deviation across consumption and variability features")

    return (
        f"{row['behavior_category']} — "
        + "; ".join(reasons)
        + ". Requires verification (anomaly is not proof of theft)."
    )


def score_anomaly_risk(
    df_detected: pd.DataFrame,
    config: RiskScoringConfig | None = None,
) -> pd.DataFrame:
    """Compute transparent 0-100 investigation priority scores and explanations."""
    if df_detected.empty:
        raise ValueError("df_detected cannot be empty.")

    cfg = config or RiskScoringConfig()
    cfg.validate()

    out = df_detected.copy()
    has_hist = (
        out["has_sufficient_history"].astype(bool)
        if "has_sufficient_history" in out.columns
        else pd.Series(True, index=out.index)
    )

    # 1. Magnitude of deviation from 14-day rolling baseline (capped at 200% / |z|=6)
    abs_pct_dev = np.abs(out.get("pct_dev_rolling_14d", pd.Series(0.0, index=out.index)).astype(float))
    abs_z = np.abs(out.get("rolling_14d_zscore", pd.Series(0.0, index=out.index)).astype(float))
    dev_component = np.maximum(
        np.clip(abs_pct_dev / 200.0, 0.0, 1.0),
        np.clip(abs_z / 6.0, 0.0, 1.0),
    )

    # 2. Repeated unusual consumption in past 14 days
    recent_repeats = (
        out.get("rolling_14d_drop_count", pd.Series(0, index=out.index)).astype(float)
        + out.get("rolling_14d_spike_count", pd.Series(0, index=out.index)).astype(float)
    )
    repeat_component = np.clip(recent_repeats / 5.0, 0.0, 1.0)

    # 3. Sudden and sustained consumption drops
    baseline = out.get("rolling_14d_mean", pd.Series(0.0, index=out.index)).astype(float)
    pct_dev = out.get("pct_dev_rolling_14d", pd.Series(0.0, index=out.index)).astype(float)
    consec_zero = out.get("consecutive_zero_days", pd.Series(0, index=out.index)).astype(float)
    is_active_drop = (baseline >= 0.5) & (pct_dev <= -50.0)
    drop_strength = np.where(is_active_drop, np.clip((-pct_dev - 40.0) / 60.0, 0.0, 1.0), 0.0)
    sustained_zero = np.where(baseline >= 0.5, np.clip(consec_zero / 4.0, 0.0, 1.0), 0.0)
    drop_component = np.maximum(drop_strength, sustained_zero)

    # 4. Agreement between independent detectors (3 statistical + 3 ML = 6 total)
    stat_votes = out.get("stat_votes", pd.Series(0, index=out.index)).astype(int)
    ml_votes = out.get("ml_votes", pd.Series(0, index=out.index)).astype(int)
    total_votes = stat_votes + ml_votes
    out["total_method_votes"] = total_votes
    agreement_component = np.clip(total_votes / 5.0, 0.0, 1.0)

    # 5. Duration of abnormal / near-zero behavior
    consec_unusual = out.get("consecutive_unusual_days", pd.Series(0, index=out.index)).astype(float)
    duration_component = np.clip(np.maximum(consec_unusual, consec_zero) / 5.0, 0.0, 1.0)

    raw_score = (
        cfg.weight_deviation_magnitude * dev_component
        + cfg.weight_repeated_unusual * repeat_component
        + cfg.weight_sudden_sustained_drop * drop_component
        + cfg.weight_method_agreement * agreement_component
        + cfg.weight_abnormal_duration * duration_component
    )
    out["risk_score"] = np.where(has_hist, np.round(np.clip(raw_score, 0.0, 100.0), 2), 0.0)

    # Priority category assignment
    out["risk_priority"] = np.select(
        [
            ~has_hist,
            out["risk_score"] >= cfg.high_threshold,
            out["risk_score"] >= cfg.medium_threshold,
            (out["risk_score"] >= cfg.low_threshold) | (total_votes >= 1),
        ],
        [
            "Insufficient data",
            "High priority",
            "Medium priority",
            "Low priority",
        ],
        default="Normal",
    )

    # Honest behavioral interpretation (Section 1 constraint)
    is_flagged = out["risk_priority"].isin(["Low priority", "Medium priority", "High priority"])
    potential_malfunction = is_flagged & (
        (consec_zero >= 3) | (out.get("missing_readings", pd.Series(0, index=out.index)).astype(float) >= 12)
    )
    potential_unauth = is_flagged & (~potential_malfunction) & (
        (baseline >= 1.0) & (pct_dev <= -60.0) & ((total_votes >= 2) | (recent_repeats >= 2))
    )
    out["behavior_category"] = np.select(
        [
            ~has_hist,
            ~is_flagged,
            potential_malfunction,
            potential_unauth,
        ],
        [
            "Insufficient data",
            "Normal consumption",
            "Potential meter malfunction",
            "Potential unauthorized consumption",
        ],
        default="Unusual consumption",
    )

    out["actual_kwh"] = out["total_kwh"].astype(float).round(3)
    out["expected_baseline_kwh"] = baseline.round(3)
    out["deviation_pct"] = pct_dev.round(2)

    # Build explanation strings efficiently (only detail flagged records)
    flag_cols = [
        "zscore_anomaly",
        "iqr_anomaly",
        "baseline_anomaly",
        "iforest_anomaly",
        "lof_anomaly",
        "ocsvm_anomaly",
    ]
    present_flag_cols = [c for c in flag_cols if c in out.columns]
    if present_flag_cols:
        out["flagged_by"] = out.apply(_collect_flagged_methods, axis=1)
    else:
        out["flagged_by"] = "None"

    out["explanation"] = np.where(
        out["risk_priority"] == "Normal",
        "Consumption aligns with historical baseline; no anomalous signatures flagged.",
        "",
    )
    non_normal_idx = out.index[out["risk_priority"] != "Normal"]
    if len(non_normal_idx) > 0:
        out.loc[non_normal_idx, "explanation"] = out.loc[non_normal_idx].apply(
            _build_explanation_row, axis=1
        )

    return out


def build_flagged_investigation_table(df_scored: pd.DataFrame) -> pd.DataFrame:
    """Return sorted table of prioritized records for inspection and CSV export."""
    flagged = df_scored[
        df_scored["risk_priority"].isin(["High priority", "Medium priority", "Low priority"])
    ].copy()
    cols = [
        "consumer_id",
        "timestamp",
        "actual_kwh",
        "expected_baseline_kwh",
        "deviation_pct",
        "flagged_by",
        "total_method_votes",
        "risk_score",
        "risk_priority",
        "behavior_category",
        "explanation",
    ]
    available_cols = [c for c in cols if c in flagged.columns]
    return flagged[available_cols].sort_values(
        by=["risk_score", "total_method_votes", "timestamp"],
        ascending=[False, False, False],
    ).reset_index(drop=True)


def summarize_risk_priorities(df_scored: pd.DataFrame) -> dict[str, Any]:
    """Summarize counts across the 5 priority categories and behavior classes."""
    priority_counts = {
        cat: int((df_scored["risk_priority"] == cat).sum())
        for cat in RISK_PRIORITY_ORDER
    }
    behavior_counts = {
        str(k): int(v)
        for k, v in df_scored["behavior_category"].value_counts().items()
    }
    return {
        "total_records": int(len(df_scored)),
        "priority_counts": priority_counts,
        "behavior_counts": behavior_counts,
        "methodology_note": SCORING_METHODOLOGY_NOTE,
    }
