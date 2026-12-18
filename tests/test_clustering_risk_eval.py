"""Unit tests for Modules G (clustering), H (risk_scoring), and I (evaluation)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.clustering import (
    build_consumer_clustering_features,
    evaluate_kmeans_range,
    fit_consumer_clusters,
)
from src.evaluation import (
    create_synthetic_anomaly_dataset,
    evaluate_on_synthetic_benchmark,
    evaluate_real_data_stability_and_sensitivity,
)
from src.feature_engineering import build_daily_features
from src.ml_detection import MLDetectionConfig, predict_ml_anomalies, train_ml_models
from src.risk_scoring import (
    RiskScoringConfig,
    build_flagged_investigation_table,
    score_anomaly_risk,
    summarize_risk_priorities,
)
from src.statistical_detection import run_statistical_detection


def _make_multi_consumer_daily(n_consumers: int = 12, n_days: int = 100) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    dates = pd.date_range("2013-01-01", periods=n_days, freq="D")
    frames = []
    for i in range(n_consumers):
        base = 5.0 + (i % 4) * 6.0
        noise = rng.normal(0.0, base * 0.12, size=n_days)
        vals = np.maximum(0.2, base + noise)
        if i == 0:
            vals[75:80] = 0.0  # prolonged zero outage
        if i == 1:
            vals[80:84] = base * 0.2  # sudden drop
        frames.append(
            pd.DataFrame(
                {
                    "consumer_id": f"M{i:03d}",
                    "timestamp": dates,
                    "total_kwh": vals,
                    "zero_readings": np.where(vals <= 0.05, 48, 0),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def test_clustering_elbow_silhouette_and_fit(tmp_path: Path) -> None:
    daily = _make_multi_consumer_daily(12, 60)
    feats = build_daily_features(daily)
    stat_df = run_statistical_detection(feats)

    profiles = build_consumer_clustering_features(stat_df)
    assert len(profiles) == 12

    k_eval = evaluate_kmeans_range(profiles, k_range=range(2, 6))
    assert len(k_eval) == 4
    assert (k_eval["silhouette_score"].between(-1.0, 1.0)).all()

    out_profiles, cluster_stats, artifact = fit_consumer_clusters(
        profiles, n_clusters=4, save_path=tmp_path / "cluster.joblib"
    )
    assert (tmp_path / "cluster.joblib").exists()
    assert len(cluster_stats) == 4
    assert {"pca_1", "pca_2", "cluster_label"} <= set(out_profiles.columns)
    assert artifact["n_clusters"] == 4


def test_risk_scoring_priorities_and_validation() -> None:
    with pytest.raises(ValueError, match="sum to 100"):
        RiskScoringConfig(weight_deviation_magnitude=10.0).validate()

    daily = _make_multi_consumer_daily(4, 100)
    feats = build_daily_features(daily)
    stat_df = run_statistical_detection(feats)
    cfg = MLDetectionConfig(contamination=0.05, if_n_estimators=30, lof_n_neighbors=10)
    pipe = train_ml_models(stat_df, config=cfg, save_pipeline_path=None)
    ml_df = predict_ml_anomalies(stat_df, pipeline=pipe)

    scored = score_anomaly_risk(ml_df)
    assert set(scored["risk_priority"]).issubset(
        {"High priority", "Medium priority", "Low priority", "Normal", "Insufficient data"}
    )
    assert (scored.loc[~scored["has_sufficient_history"], "risk_priority"] == "Insufficient data").all()

    flagged_tbl = build_flagged_investigation_table(scored)
    assert not flagged_tbl.empty
    assert flagged_tbl["risk_score"].is_monotonic_decreasing

    summary = summarize_risk_priorities(scored)
    assert summary["total_records"] == len(scored)


def test_synthetic_benchmark_and_stability_evaluation(tmp_path: Path) -> None:
    daily = _make_multi_consumer_daily(10, 100)
    feats = build_daily_features(daily)
    stat_df = run_statistical_detection(feats)
    cfg = MLDetectionConfig(contamination=0.05, if_n_estimators=30, lof_n_neighbors=10)
    pipe = train_ml_models(stat_df, config=cfg, save_pipeline_path=None)
    ml_df = predict_ml_anomalies(stat_df, pipeline=pipe)

    synth = create_synthetic_anomaly_dataset(
        daily, n_consumers=8, min_days_per_consumer=90, save_dir=tmp_path
    )
    assert (tmp_path / "synthetic_test_consumption.parquet").exists()
    assert int(synth["is_synthetic_anomaly"].sum()) > 0

    eval_res = evaluate_on_synthetic_benchmark(synth, ml_pipeline=pipe)
    metrics_tbl = eval_res["metrics_table"]
    assert len(metrics_tbl) == 7
    assert (metrics_tbl["precision"].between(0.0, 1.0)).all()
    assert (metrics_tbl["recall"].between(0.0, 1.0)).all()
    assert not eval_res["scenario_breakdown"].empty

    stab = evaluate_real_data_stability_and_sensitivity(
        ml_df, ml_pipeline=pipe, contamination_grid=(0.02, 0.05)
    )
    assert len(stab["chronological_stability"]) == 2
    assert len(stab["sensitivity_analysis"]) == 2
