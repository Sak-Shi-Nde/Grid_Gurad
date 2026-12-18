"""Unit tests for src/statistical_detection.py and src/ml_detection.py."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.feature_engineering import build_daily_features
from src.ml_detection import (
    MLDetectionConfig,
    predict_ml_anomalies,
    summarize_ml_detections,
    train_ml_models,
)
from src.statistical_detection import (
    run_statistical_detection,
    summarize_statistical_detections,
)


def _build_synthetic_feature_table() -> pd.DataFrame:
    rng = np.random.default_rng(123)
    dates = pd.date_range("2013-01-01", periods=60, freq="D")
    rows = []
    for cid, base in [("C1", 10.0), ("C2", 20.0)]:
        vals = rng.normal(loc=base, scale=0.8, size=len(dates))
        if cid == "C1":
            vals[35] = 45.0  # clear sudden spike
            vals[45] = 0.2   # clear sudden drop
        rows.append(
            pd.DataFrame(
                {
                    "consumer_id": cid,
                    "timestamp": dates,
                    "total_kwh": np.maximum(0.0, vals),
                }
            )
        )
    daily = pd.concat(rows, ignore_index=True)
    return build_daily_features(daily, min_history_days=7)


def test_statistical_detection_catches_injected_spike_and_drop() -> None:
    feats = _build_synthetic_feature_table()
    stat_df = run_statistical_detection(feats)

    c1 = stat_df[stat_df["consumer_id"] == "C1"].reset_index(drop=True)
    # Day 35 spike should be flagged by all 3 statistical methods
    assert bool(c1.loc[35, "zscore_anomaly"]) is True
    assert bool(c1.loc[35, "iqr_anomaly"]) is True
    assert bool(c1.loc[35, "baseline_spike_anomaly"]) is True

    # Day 45 sudden drop should be flagged by baseline deviation
    assert bool(c1.loc[45, "baseline_drop_anomaly"]) is True
    assert c1.loc[45, "baseline_direction"] == "drop"

    # Cold-start rows (< 7 days) must never be flagged
    assert int(c1.loc[:6, "stat_votes"].sum()) == 0

    summary = summarize_statistical_detections(stat_df)
    assert summary["zscore_flagged_count"] >= 1
    assert summary["baseline_drop_flagged_count"] >= 1


def test_ml_pipeline_train_save_load_and_score(tmp_path: Path) -> None:
    feats = _build_synthetic_feature_table()
    model_path = tmp_path / "ml_pipeline.joblib"
    cfg = MLDetectionConfig(
        contamination=0.05,
        if_n_estimators=50,
        lof_n_neighbors=10,
        ocsvm_nu=0.05,
        train_fraction=0.65,
    )
    pipeline = train_ml_models(feats, config=cfg, save_pipeline_path=model_path)
    assert model_path.exists()
    assert set(pipeline["models"].keys()) == {
        "isolation_forest",
        "local_outlier_factor",
        "one_class_svm",
    }

    scored = predict_ml_anomalies(feats, pipeline_path=model_path)
    c1 = scored[scored["consumer_id"] == "C1"].reset_index(drop=True)

    # Spike day 35 and drop day 45 should score higher than median normal days
    median_normal = float(c1["ml_consensus_score"].median())
    assert float(c1.loc[35, "ml_consensus_score"]) > median_normal
    assert float(c1.loc[45, "ml_consensus_score"]) > median_normal

    # Custom contamination slider adjustment works cleanly
    custom = predict_ml_anomalies(feats, pipeline=pipeline, custom_contamination=0.10)
    assert int(custom["iforest_anomaly"].sum()) >= int(scored["iforest_anomaly"].sum())

    comp = summarize_ml_detections(scored)
    assert len(comp) == 3
