"""Model validation, synthetic anomaly benchmarking, and stability analysis (Module I).

Because the Low Carbon London smart-meter dataset does not include verified
electricity theft ground-truth labels, this module:
1. Never fabricates accuracy on unlabelled real observations.
2. Generates a strictly separate synthetic anomaly benchmark (``data/synthetic/``)
   by injecting known fault and tampering patterns into real consumer histories.
3. Evaluates Confusion Matrix, Precision, Recall, F1, ROC-AUC, and PR-AUC on
   the synthetic benchmark.
4. Evaluates chronological train-vs-test rate stability and threshold sensitivity
   on the real unlabelled dataset.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.feature_engineering import build_daily_features
from src.ml_detection import predict_ml_anomalies
from src.risk_scoring import score_anomaly_risk
from src.statistical_detection import run_statistical_detection

logger = logging.getLogger(__name__)

UNSUPERVISED_EVALUATION_LIMITATIONS = (
    "1. Synthetic anomalies test detection sensitivity against modeled patterns "
    "(sudden drops, zero flatlines, intermittent drops, and spikes) and do not "
    "represent all real-world fraud or appliance behaviors. "
    "2. Real-data observations lack verified theft labels, so real-world alerts "
    "cannot yield true precision/recall without field inspection outcomes; "
    "legitimate lifestyle events (vacations, electric heating) can still trigger "
    "false positives."
)


def create_synthetic_anomaly_dataset(
    daily_df: pd.DataFrame,
    n_consumers: int = 20,
    min_days_per_consumer: int = 90,
    random_state: int = 42,
    save_dir: str | Path | None = Path("data/synthetic"),
) -> pd.DataFrame:
    """Create a controlled synthetic anomaly test dataset from real consumer series.

    Selects consumers with sufficient continuous history, preserves the first
    portion as clean baseline history, and injects 4 distinct labeled anomaly
    scenarios into later days while clearly tracking ``is_synthetic_anomaly``
    and ``synthetic_anomaly_type``.
    """
    if daily_df.empty:
        raise ValueError("daily_df cannot be empty.")

    df = daily_df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["total_kwh"] = df["total_kwh"].astype(float)

    # Pick consumers with active consumption and long continuous series
    stats = (
        df.groupby("consumer_id", observed=True)["total_kwh"]
        .agg(["count", "mean", "median"])
        .reset_index()
    )
    eligible_ids = stats[
        (stats["count"] >= min_days_per_consumer) & (stats["median"] >= 2.0)
    ]["consumer_id"].tolist()
    if not eligible_ids:
        eligible_ids = stats[stats["count"] >= min_days_per_consumer]["consumer_id"].tolist()
    if not eligible_ids:
        raise ValueError("No consumers meet min_days_per_consumer for synthetic benchmark.")

    rng = np.random.default_rng(random_state)
    chosen_count = min(n_consumers, len(eligible_ids))
    chosen_ids = list(rng.choice(eligible_ids, size=chosen_count, replace=False))

    subset = (
        df[df["consumer_id"].isin(chosen_ids)]
        .sort_values(["consumer_id", "timestamp"])
        .reset_index(drop=True)
    )
    subset["is_synthetic_anomaly"] = 0
    subset["synthetic_anomaly_type"] = "normal"

    # Inject controlled anomalies across half the chosen consumers (other half stay clean controls)
    scenarios = [
        "sudden_sustained_drop",
        "zero_flatline_fault",
        "intermittent_tampering",
        "meter_spike_fault",
    ]
    inject_ids = chosen_ids[: max(1, chosen_count // 2)]

    for idx_c, cid in enumerate(inject_ids):
        mask = subset["consumer_id"] == cid
        c_indices = subset.index[mask].to_numpy()
        n = len(c_indices)
        scenario = scenarios[idx_c % len(scenarios)]
        start = max(35, int(n * 0.55))

        if scenario == "sudden_sustained_drop" and start + 7 < n:
            target = c_indices[start : start + 7]
            subset.loc[target, "total_kwh"] *= rng.uniform(0.15, 0.28, size=len(target))
            subset.loc[target, "is_synthetic_anomaly"] = 1
            subset.loc[target, "synthetic_anomaly_type"] = scenario
        elif scenario == "zero_flatline_fault" and start + 5 < n:
            target = c_indices[start : start + 5]
            subset.loc[target, "total_kwh"] = 0.0
            if "zero_readings" in subset.columns:
                subset.loc[target, "zero_readings"] = 48
            subset.loc[target, "is_synthetic_anomaly"] = 1
            subset.loc[target, "synthetic_anomaly_type"] = scenario
        elif scenario == "intermittent_tampering" and start + 15 < n:
            target = c_indices[start : start + 15 : 3]
            subset.loc[target, "total_kwh"] *= rng.uniform(0.18, 0.30, size=len(target))
            subset.loc[target, "is_synthetic_anomaly"] = 1
            subset.loc[target, "synthetic_anomaly_type"] = scenario
        elif scenario == "meter_spike_fault" and start + 2 < n:
            target = c_indices[start : start + 2]
            subset.loc[target, "total_kwh"] *= rng.uniform(3.5, 4.8, size=len(target))
            subset.loc[target, "is_synthetic_anomaly"] = 1
            subset.loc[target, "synthetic_anomaly_type"] = scenario

    if save_dir is not None:
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        subset.to_parquet(out_dir / "synthetic_test_consumption.parquet", index=False)
        subset.to_csv(out_dir / "synthetic_test_consumption.csv", index=False)
        logger.info(
            "Saved synthetic benchmark (%d rows, %d injected anomalies) to %s",
            len(subset),
            int(subset["is_synthetic_anomaly"].sum()),
            out_dir,
        )

    return subset


def evaluate_on_synthetic_benchmark(
    synthetic_daily_df: pd.DataFrame,
    ml_pipeline: dict[str, Any],
    min_history_days: int = 7,
) -> dict[str, Any]:
    """Run the full detection pipeline on synthetic data and compute supervised metrics."""
    feats = build_daily_features(synthetic_daily_df, min_history_days=min_history_days)
    stat_df = run_statistical_detection(feats)
    ml_df = predict_ml_anomalies(stat_df, pipeline=ml_pipeline)
    scored = score_anomaly_risk(ml_df)

    # Evaluate only records with sufficient history (after cold start)
    eval_df = scored[scored["has_sufficient_history"].astype(bool)].copy()
    y_true = eval_df["is_synthetic_anomaly"].astype(int).to_numpy()
    if len(np.unique(y_true)) < 2:
        raise ValueError("Synthetic evaluation set must contain both normal and anomalous classes.")

    detectors: list[tuple[str, str, str | None]] = [
        ("Z-Score (|z|>=3)", "zscore_anomaly", "stat_zscore"),
        ("IQR (k=1.5)", "iqr_anomaly", None),
        ("Historical Baseline", "baseline_anomaly", "pct_dev_rolling_14d"),
        ("Isolation Forest", "iforest_anomaly", "iforest_score"),
        ("Local Outlier Factor", "lof_anomaly", "lof_score"),
        ("One-Class SVM", "ocsvm_anomaly", "ocsvm_score"),
        ("GridGuard Risk Score (>=25)", "risk_flag", "risk_score"),
    ]
    eval_df["risk_flag"] = eval_df["risk_score"] >= 25.0
    # Use absolute z-score and absolute pct dev for ranking curves
    eval_df["_abs_z"] = np.abs(eval_df["stat_zscore"].astype(float))
    eval_df["_abs_pct_dev"] = np.abs(eval_df["pct_dev_rolling_14d"].astype(float))

    score_override = {
        "stat_zscore": "_abs_z",
        "pct_dev_rolling_14d": "_abs_pct_dev",
    }

    metrics_rows: list[dict[str, Any]] = []
    curves: dict[str, dict[str, list[float]]] = {}

    for name, flag_col, score_col in detectors:
        y_pred = eval_df[flag_col].astype(int).to_numpy()
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        prec = float(precision_score(y_true, y_pred, zero_division=0))
        rec = float(recall_score(y_true, y_pred, zero_division=0))
        f1 = float(f1_score(y_true, y_pred, zero_division=0))

        roc_auc: float | None = None
        pr_auc: float | None = None
        if score_col is not None:
            actual_score_col = score_override.get(score_col, score_col)
            y_score = eval_df[actual_score_col].astype(float).to_numpy()
            roc_auc = round(float(roc_auc_score(y_true, y_score)), 4)
            pr_auc = round(float(average_precision_score(y_true, y_score)), 4)
            fpr, tpr, _ = roc_curve(y_true, y_score)
            p_curve, r_curve, _ = precision_recall_curve(y_true, y_score)
            curves[name] = {
                "fpr": [round(float(x), 4) for x in fpr[:: max(1, len(fpr) // 100)]],
                "tpr": [round(float(x), 4) for x in tpr[:: max(1, len(tpr) // 100)]],
                "pr_precision": [round(float(x), 4) for x in p_curve[:: max(1, len(p_curve) // 100)]],
                "pr_recall": [round(float(x), 4) for x in r_curve[:: max(1, len(r_curve) // 100)]],
            }

        metrics_rows.append(
            {
                "method": name,
                "tp": int(tp),
                "fp": int(fp),
                "tn": int(tn),
                "fn": int(fn),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1_score": round(f1, 4),
                "roc_auc": roc_auc,
                "pr_auc": pr_auc,
            }
        )

    # Scenario-level recall breakdown
    scenario_rows = []
    anom_only = eval_df[eval_df["is_synthetic_anomaly"] == 1]
    for scenario_name, grp in anom_only.groupby("synthetic_anomaly_type"):
        scenario_rows.append(
            {
                "scenario": scenario_name,
                "injected_days": int(len(grp)),
                "baseline_recall": round(float(grp["baseline_anomaly"].mean()), 4),
                "iforest_recall": round(float(grp["iforest_anomaly"].mean()), 4),
                "lof_recall": round(float(grp["lof_anomaly"].mean()), 4),
                "ocsvm_recall": round(float(grp["ocsvm_anomaly"].mean()), 4),
                "risk_score_recall": round(float((grp["risk_score"] >= 25.0).mean()), 4),
            }
        )

    return {
        "evaluation_rows": int(len(eval_df)),
        "injected_anomalies": int(y_true.sum()),
        "metrics_table": pd.DataFrame(metrics_rows),
        "scenario_breakdown": pd.DataFrame(scenario_rows),
        "curves": curves,
        "limitations": UNSUPERVISED_EVALUATION_LIMITATIONS,
    }


def evaluate_real_data_stability_and_sensitivity(
    df_scored: pd.DataFrame,
    ml_pipeline: dict[str, Any],
    contamination_grid: tuple[float, ...] = (0.01, 0.03, 0.05, 0.10),
) -> dict[str, pd.DataFrame]:
    """Assess chronological train-vs-test rate stability and threshold sensitivity."""
    eligible = df_scored[df_scored["has_sufficient_history"].astype(bool)].copy()
    eligible["timestamp"] = pd.to_datetime(eligible["timestamp"])
    cutoff = pd.to_datetime(ml_pipeline["train_cutoff_timestamp"])

    eligible["split"] = np.where(eligible["timestamp"] <= cutoff, "Train Period", "Test Period")

    stability_rows = []
    for split_name in ("Train Period", "Test Period"):
        sub = eligible[eligible["split"] == split_name]
        if sub.empty:
            continue
        stability_rows.append(
            {
                "split": split_name,
                "rows": int(len(sub)),
                "zscore_pct": round(float(sub["zscore_anomaly"].mean() * 100.0), 3),
                "iqr_pct": round(float(sub["iqr_anomaly"].mean() * 100.0), 3),
                "baseline_pct": round(float(sub["baseline_anomaly"].mean() * 100.0), 3),
                "iforest_pct": round(float(sub["iforest_anomaly"].mean() * 100.0), 3),
                "lof_pct": round(float(sub["lof_anomaly"].mean() * 100.0), 3),
                "ocsvm_pct": round(float(sub["ocsvm_anomaly"].mean() * 100.0), 3),
            }
        )

    sens_rows = []
    for c in contamination_grid:
        rescored = predict_ml_anomalies(
            eligible, pipeline=ml_pipeline, custom_contamination=c
        )
        sens_rows.append(
            {
                "contamination": c,
                "iforest_flagged": int(rescored["iforest_anomaly"].sum()),
                "lof_flagged": int(rescored["lof_anomaly"].sum()),
                "ocsvm_flagged": int(rescored["ocsvm_anomaly"].sum()),
                "all_3_ml_agree": int((rescored["ml_votes"] == 3).sum()),
            }
        )

    return {
        "chronological_stability": pd.DataFrame(stability_rows),
        "sensitivity_analysis": pd.DataFrame(sens_rows),
    }
