"""End-to-end reproducible pipeline runner for GridGuard.

Executes Modules A through I sequentially on ``data/raw/`` CSV partitions
(and optionally downloads the sample Low Carbon London partitions when
``data/raw/`` is empty and ``--download-sample`` is passed).

Usage (Windows PowerShell):
    .\\.venv\\Scripts\\python.exe run_pipeline.py
    .\\.venv\\Scripts\\python.exe run_pipeline.py --download-sample
"""

from __future__ import annotations

import argparse
import json
import logging
import urllib.request
from pathlib import Path

from src.clustering import (
    build_consumer_clustering_features,
    evaluate_kmeans_range,
    fit_consumer_clusters,
)
from src.data_cleaning import aggregate_consumption, clean_consumption_data, format_preprocessing_report_markdown
from src.data_loader import (
    format_data_quality_report_markdown,
    generate_data_quality_report,
    load_raw_directory,
)
from src.evaluation import (
    create_synthetic_anomaly_dataset,
    evaluate_on_synthetic_benchmark,
    evaluate_real_data_stability_and_sensitivity,
)
from src.exploratory_analysis import save_static_eda_suite
from src.feature_engineering import build_daily_features
from src.ml_detection import (
    MLDetectionConfig,
    predict_ml_anomalies,
    summarize_ml_detections,
    train_ml_models,
)
from src.risk_scoring import (
    build_flagged_investigation_table,
    score_anomaly_risk,
    summarize_risk_priorities,
)
from src.statistical_detection import (
    StatisticalThresholds,
    run_statistical_detection,
    summarize_statistical_detections,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("gridguard.pipeline")

SAMPLE_BASE_URL = (
    "https://huggingface.co/datasets/Sufiyan83/"
    "Low-Carbon-London-Smart-Meter-Cleaned-FeatureReady/resolve/main/"
    "Partitioned%20LCL%20Data/Small%20LCL%20Data/"
)
SAMPLE_FILES = (
    "LCL-June2015v2_0.csv",
    "LCL-June2015v2_1.csv",
    "LCL-June2015v2_2.csv",
    "LCL-June2015v2_140.csv",
)


def download_sample_data(raw_dir: Path) -> None:
    """Download the 4 Low Carbon London CSV partitions into ``raw_dir``."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    for fname in SAMPLE_FILES:
        dest = raw_dir / fname
        if dest.exists():
            logger.info("Already present: %s", dest.name)
            continue
        url = SAMPLE_BASE_URL + fname
        logger.info("Downloading %s ...", fname)
        req = urllib.request.Request(url, headers={"User-Agent": "GridGuard/1.0"})
        with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as fh:
            fh.write(resp.read())
        logger.info("Saved %s (%.2f MB)", dest.name, dest.stat().st_size / 1e6)


def run_full_pipeline(
    base_dir: str | Path = ".",
    download_sample: bool = False,
    skip_eda_plots: bool = False,
) -> None:
    """Execute the complete GridGuard Data Science & ML pipeline."""
    root = Path(base_dir)
    raw_dir = root / "data" / "raw"
    processed_dir = root / "data" / "processed"
    synthetic_dir = root / "data" / "synthetic"
    models_dir = root / "models"
    reports_dir = root / "outputs" / "reports"
    results_dir = root / "outputs" / "results"
    figures_dir = root / "outputs" / "figures"

    for d in (processed_dir, synthetic_dir, models_dir, reports_dir, results_dir, figures_dir):
        d.mkdir(parents=True, exist_ok=True)

    if download_sample:
        download_sample_data(raw_dir)

    logger.info("Module A: Loading raw data and building Data Quality Report...")
    df_raw = load_raw_directory(raw_dir)
    dq_report = generate_data_quality_report(df_raw)
    (reports_dir / "data_quality_report.md").write_text(
        format_data_quality_report_markdown(dq_report), encoding="utf-8"
    )
    (reports_dir / "data_quality_report.json").write_text(
        json.dumps(dq_report, indent=2), encoding="utf-8"
    )

    logger.info("Module B: Preprocessing and aggregating to daily Parquet...")
    df_clean, prep_report = clean_consumption_data(
        df_raw,
        expected_freq_minutes=30.0,
        impute_short_gaps=False,
        save_processed_path=processed_dir / "cleaned_consumption.parquet",
    )
    (reports_dir / "preprocessing_report.md").write_text(
        format_preprocessing_report_markdown(prep_report), encoding="utf-8"
    )
    (reports_dir / "preprocessing_report.json").write_text(
        json.dumps(prep_report, indent=2), encoding="utf-8"
    )
    df_daily = aggregate_consumption(df_clean, freq="D")
    df_daily.to_parquet(processed_dir / "daily_consumption.parquet", index=False)

    if not skip_eda_plots:
        logger.info("Module C: Generating static EDA figures...")
        eda_summary = save_static_eda_suite(df_clean, df_daily, output_dir=figures_dir)
        (reports_dir / "eda_summary.json").write_text(
            json.dumps(eda_summary, indent=2), encoding="utf-8"
        )

    logger.info("Module D: Engineering leakage-free daily features...")
    df_features = build_daily_features(
        df_daily,
        min_history_days=7,
        save_path=processed_dir / "daily_features.parquet",
    )

    logger.info("Module E: Running statistical anomaly detectors...")
    df_stat = run_statistical_detection(df_features, StatisticalThresholds())
    stat_summary = summarize_statistical_detections(df_stat)
    (results_dir / "statistical_detection_summary.json").write_text(
        json.dumps(stat_summary, indent=2), encoding="utf-8"
    )

    logger.info("Module F: Training and scoring ML anomaly detectors...")
    ml_pipeline = train_ml_models(
        df_stat,
        config=MLDetectionConfig(contamination=0.03, ocsvm_nu=0.03),
        save_pipeline_path=models_dir / "gridguard_ml_pipeline.joblib",
    )
    df_ml = predict_ml_anomalies(df_stat, pipeline=ml_pipeline)
    df_ml.to_parquet(processed_dir / "anomaly_scored_daily.parquet", index=False)
    summarize_ml_detections(df_ml).to_csv(
        results_dir / "ml_detection_comparison.csv", index=False
    )

    logger.info("Module G: Clustering consumer behavioral profiles...")
    profiles = build_consumer_clustering_features(df_ml)
    k_eval = evaluate_kmeans_range(profiles, k_range=range(2, 9))
    k_eval.to_csv(results_dir / "kmeans_k_evaluation.csv", index=False)
    best_k = int(
        k_eval[k_eval["k"] >= 3]
        .sort_values("silhouette_score", ascending=False)
        .iloc[0]["k"]
    )
    clustered, cluster_stats, _ = fit_consumer_clusters(
        profiles,
        n_clusters=best_k,
        save_path=models_dir / "gridguard_clustering.joblib",
    )
    clustered.to_parquet(processed_dir / "consumer_clusters.parquet", index=False)
    cluster_stats.to_csv(results_dir / "cluster_profiles.csv", index=False)

    logger.info("Module H: Computing transparent 0-100 risk priority scores...")
    df_prioritized = score_anomaly_risk(df_ml)
    df_prioritized.to_parquet(processed_dir / "risk_prioritized_daily.parquet", index=False)
    build_flagged_investigation_table(df_prioritized).to_csv(
        results_dir / "flagged_investigation_queue.csv", index=False
    )
    (results_dir / "risk_priority_summary.json").write_text(
        json.dumps(summarize_risk_priorities(df_prioritized), indent=2),
        encoding="utf-8",
    )

    logger.info("Module I: Evaluating on synthetic benchmark & real stability...")
    synth_df = create_synthetic_anomaly_dataset(
        df_daily, n_consumers=20, min_days_per_consumer=90, save_dir=synthetic_dir
    )
    eval_res = evaluate_on_synthetic_benchmark(synth_df, ml_pipeline=ml_pipeline)
    eval_res["metrics_table"].to_csv(
        results_dir / "synthetic_benchmark_metrics.csv", index=False
    )
    eval_res["scenario_breakdown"].to_csv(
        results_dir / "synthetic_scenario_recall.csv", index=False
    )
    (results_dir / "synthetic_curves.json").write_text(
        json.dumps(eval_res["curves"], indent=2), encoding="utf-8"
    )
    stab = evaluate_real_data_stability_and_sensitivity(
        df_prioritized, ml_pipeline=ml_pipeline
    )
    stab["chronological_stability"].to_csv(
        results_dir / "chronological_stability.csv", index=False
    )
    stab["sensitivity_analysis"].to_csv(
        results_dir / "sensitivity_analysis.csv", index=False
    )
    logger.info("GridGuard pipeline finished successfully.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the complete GridGuard pipeline.")
    parser.add_argument(
        "--download-sample",
        action="store_true",
        help="Download the 4 Low Carbon London sample CSV partitions into data/raw/.",
    )
    parser.add_argument(
        "--skip-eda-plots",
        action="store_true",
        help="Skip regenerating static PNG plots in outputs/figures/.",
    )
    args = parser.parse_args()
    run_full_pipeline(
        download_sample=args.download_sample,
        skip_eda_plots=args.skip_eda_plots,
    )
