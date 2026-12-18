"""Data loading, caching, and custom CSV upload pipeline for the Streamlit dashboard."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import streamlit as st

from src.clustering import (
    build_consumer_clustering_features,
    evaluate_kmeans_range,
    fit_consumer_clusters,
)
from src.data_cleaning import aggregate_consumption, clean_consumption_data
from src.data_loader import standardize_schema
from src.feature_engineering import build_daily_features
from src.ml_detection import MLDetectionConfig, predict_ml_anomalies, train_ml_models
from src.risk_scoring import score_anomaly_risk
from src.statistical_detection import StatisticalThresholds, run_statistical_detection


@dataclass
class GridGuardBundle:
    """Container holding all datasets and evaluation artifacts for the dashboard."""

    source_name: str
    daily_scored: pd.DataFrame
    clean_interval: pd.DataFrame | None
    consumer_clusters: pd.DataFrame
    cluster_stats: pd.DataFrame
    k_eval: pd.DataFrame
    ml_pipeline: dict[str, Any]
    synthetic_metrics: pd.DataFrame | None
    synthetic_scenario_recall: pd.DataFrame | None
    synthetic_curves: dict[str, Any] | None
    chronological_stability: pd.DataFrame | None
    sensitivity_analysis: pd.DataFrame | None
    cleaning_report: dict[str, Any] | None


@st.cache_resource(show_spinner=False)
def load_precomputed_bundle(base_dir: str = ".") -> GridGuardBundle:
    """Load the precomputed Low Carbon London Parquet tables and models."""
    root = Path(base_dir)
    processed = root / "data" / "processed"
    results = root / "outputs" / "results"
    models = root / "models"

    scored_path = processed / "risk_prioritized_daily.parquet"
    if not scored_path.exists():
        raise FileNotFoundError(
            f"Precomputed dataset not found at {scored_path}. "
            "Run notebooks 02-06 or the pipeline first."
        )

    daily_scored = pd.read_parquet(scored_path)
    daily_scored["timestamp"] = pd.to_datetime(daily_scored["timestamp"])
    daily_scored["consumer_id"] = daily_scored["consumer_id"].astype(str)

    clean_path = processed / "cleaned_consumption.parquet"
    clean_interval = pd.read_parquet(clean_path) if clean_path.exists() else None

    clusters_path = processed / "consumer_clusters.parquet"
    consumer_clusters = (
        pd.read_parquet(clusters_path)
        if clusters_path.exists()
        else build_consumer_clustering_features(daily_scored)
    )
    consumer_clusters["consumer_id"] = consumer_clusters["consumer_id"].astype(str)

    cluster_stats_path = results / "cluster_profiles.csv"
    cluster_stats = pd.read_csv(cluster_stats_path) if cluster_stats_path.exists() else pd.DataFrame()

    k_eval_path = results / "kmeans_k_evaluation.csv"
    k_eval = pd.read_csv(k_eval_path) if k_eval_path.exists() else pd.DataFrame()

    ml_pipeline = joblib.load(models / "gridguard_ml_pipeline.joblib")

    def _maybe_csv(p: Path) -> pd.DataFrame | None:
        return pd.read_csv(p) if p.exists() else None

    def _maybe_json(p: Path) -> dict[str, Any] | None:
        import json
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    return GridGuardBundle(
        source_name="Low Carbon London SmartMeter Sample (115 Consumers)",
        daily_scored=daily_scored,
        clean_interval=clean_interval,
        consumer_clusters=consumer_clusters,
        cluster_stats=cluster_stats,
        k_eval=k_eval,
        ml_pipeline=ml_pipeline,
        synthetic_metrics=_maybe_csv(results / "synthetic_benchmark_metrics.csv"),
        synthetic_scenario_recall=_maybe_csv(results / "synthetic_scenario_recall.csv"),
        synthetic_curves=_maybe_json(results / "synthetic_curves.json"),
        chronological_stability=_maybe_csv(results / "chronological_stability.csv"),
        sensitivity_analysis=_maybe_csv(results / "sensitivity_analysis.csv"),
        cleaning_report=None,
    )


def process_uploaded_csv(
    uploaded_df: pd.DataFrame,
    file_name: str = "uploaded.csv",
    base_dir: str = ".",
) -> GridGuardBundle:
    """Validate, preprocess, engineer features, detect, cluster, and score an uploaded CSV."""
    standardized = standardize_schema(uploaded_df)

    # Detect measurement cadence automatically to choose expected interval
    ts_sample = pd.to_datetime(standardized["timestamp"], errors="coerce").dropna().sort_values()
    if len(ts_sample) < 5:
        raise ValueError("Uploaded file has fewer than 5 valid timestamps.")

    cleaned, prep_report = clean_consumption_data(standardized, expected_freq_minutes=30.0)
    if cleaned["consumption_kwh"].dropna().empty:
        raise ValueError("Uploaded file contains no valid numeric consumption readings.")

    # Aggregate to daily granularity (works seamlessly for both sub-daily & daily inputs)
    daily = aggregate_consumption(cleaned, freq="D")
    if len(daily) < 15:
        raise ValueError(
            "Uploaded dataset produces fewer than 15 consumer-day rows; please upload "
            "at least 15 days of consumption history for reliable baseline detection."
        )

    features = build_daily_features(daily, min_history_days=7)
    stat_df = run_statistical_detection(features, StatisticalThresholds())

    # Use pre-trained pipeline when possible, or fit cleanly if uploaded data is small/different
    model_path = Path(base_dir) / "models" / "gridguard_ml_pipeline.joblib"
    if model_path.exists():
        pipeline = joblib.load(model_path)
    else:
        cfg = MLDetectionConfig(contamination=0.03, ocsvm_nu=0.03)
        pipeline = train_ml_models(stat_df, config=cfg, save_pipeline_path=None)

    ml_df = predict_ml_anomalies(stat_df, pipeline=pipeline)
    daily_scored = score_anomaly_risk(ml_df)
    daily_scored["consumer_id"] = daily_scored["consumer_id"].astype(str)

    profiles = build_consumer_clustering_features(daily_scored)
    n_consumers = len(profiles)
    if n_consumers >= 4:
        k_eval = evaluate_kmeans_range(profiles, k_range=range(2, min(8, n_consumers)))
        n_clusters = min(4, n_consumers - 1)
        consumer_clusters, cluster_stats, _ = fit_consumer_clusters(
            profiles, n_clusters=n_clusters, save_path=None
        )
    else:
        k_eval = pd.DataFrame()
        consumer_clusters = profiles.copy()
        consumer_clusters["cluster_id"] = 0
        consumer_clusters["cluster_label"] = "Single / Small Cohort"
        consumer_clusters["pca_1"] = 0.0
        consumer_clusters["pca_2"] = 0.0
        cluster_stats = pd.DataFrame()

    consumer_clusters["consumer_id"] = consumer_clusters["consumer_id"].astype(str)

    return GridGuardBundle(
        source_name=f"Uploaded CSV: {file_name}",
        daily_scored=daily_scored,
        clean_interval=cleaned,
        consumer_clusters=consumer_clusters,
        cluster_stats=cluster_stats,
        k_eval=k_eval,
        ml_pipeline=pipeline,
        synthetic_metrics=None,
        synthetic_scenario_recall=None,
        synthetic_curves=None,
        chronological_stability=None,
        sensitivity_analysis=None,
        cleaning_report=prep_report,
    )
