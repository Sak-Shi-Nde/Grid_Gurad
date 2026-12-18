"""Consumer behavior clustering (Module G) for GridGuard.

Builds consumer-level behavioral profiles, evaluates K-Means across k=2..8
using the Elbow (inertia) and Silhouette metrics, fits the selected clustering
model with StandardScaler, projects profiles into 2D PCA space, and derives
cluster labels strictly from observed cluster statistics.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

CLUSTER_FEATURE_COLUMNS: list[str] = [
    "mean_daily_kwh",
    "std_daily_kwh",
    "cv",
    "peak_to_avg_ratio",
    "unusual_reading_rate",
    "mean_abs_baseline_dev_pct",
    "zero_day_rate",
]

HIGH_CONSUMPTION_NOTE = (
    "High average electricity consumption alone is NOT suspicious. Large households, "
    "electric space/water heating, EV chargers, or home workshops naturally exhibit "
    "high, steady baselines. Investigation priority focuses on unexplained sudden drops, "
    "erratic shifts, and deviations relative to each consumer's own historical baseline."
)


def build_consumer_clustering_features(df_scored: pd.DataFrame) -> pd.DataFrame:
    """Aggregate daily feature/anomaly records into one behavioral row per consumer."""
    if df_scored.empty:
        raise ValueError("df_scored cannot be empty.")

    df = df_scored.copy()
    df["total_kwh"] = df["total_kwh"].astype(float)
    eps = 0.05

    if "baseline_anomaly" in df.columns:
        df["_is_unusual"] = df["baseline_anomaly"].astype(bool)
    else:
        df["_is_unusual"] = False

    if "pct_dev_rolling_14d" in df.columns:
        df["_abs_pct_dev"] = np.abs(df["pct_dev_rolling_14d"].astype(float)).clip(upper=500.0)
    else:
        df["_abs_pct_dev"] = 0.0

    df["_is_zero_day"] = df["total_kwh"] <= eps

    agg_spec: dict[str, tuple[str, Any]] = {
        "days_observed": ("total_kwh", "count"),
        "mean_daily_kwh": ("total_kwh", "mean"),
        "median_daily_kwh": ("total_kwh", "median"),
        "std_daily_kwh": ("total_kwh", "std"),
        "max_daily_kwh": ("total_kwh", "max"),
        "unusual_days": ("_is_unusual", "sum"),
        "mean_abs_baseline_dev_pct": ("_abs_pct_dev", "mean"),
        "zero_days": ("_is_zero_day", "sum"),
    }
    if "tariff_type" in df.columns:
        agg_spec["tariff_type"] = ("tariff_type", "first")

    profiles = df.groupby("consumer_id", observed=True).agg(**agg_spec).reset_index()
    profiles["std_daily_kwh"] = profiles["std_daily_kwh"].fillna(0.0)
    profiles["cv"] = np.where(
        profiles["mean_daily_kwh"] > eps,
        profiles["std_daily_kwh"] / profiles["mean_daily_kwh"],
        0.0,
    )
    profiles["peak_to_avg_ratio"] = np.where(
        profiles["mean_daily_kwh"] > eps,
        profiles["max_daily_kwh"] / profiles["mean_daily_kwh"],
        1.0,
    )
    profiles["unusual_reading_rate"] = np.where(
        profiles["days_observed"] > 0,
        profiles["unusual_days"] / profiles["days_observed"],
        0.0,
    )
    profiles["zero_day_rate"] = np.where(
        profiles["days_observed"] > 0,
        profiles["zero_days"] / profiles["days_observed"],
        0.0,
    )
    return profiles


def evaluate_kmeans_range(
    consumer_profiles: pd.DataFrame,
    k_range: range = range(2, 9),
    random_state: int = 42,
) -> pd.DataFrame:
    """Compute Elbow inertia and Silhouette scores across candidate cluster counts."""
    n_consumers = len(consumer_profiles)
    if n_consumers < 3:
        raise ValueError("Need at least 3 consumers to evaluate clustering.")

    X = np.nan_to_num(
        consumer_profiles[CLUSTER_FEATURE_COLUMNS].astype(float).to_numpy(),
        nan=0.0,
    )
    X_scaled = StandardScaler().fit_transform(X)

    rows = []
    for k in k_range:
        if k >= n_consumers:
            break
        km = KMeans(n_clusters=k, n_init=20, random_state=random_state)
        labels = km.fit_predict(X_scaled)
        sil = float(silhouette_score(X_scaled, labels))
        rows.append(
            {
                "k": int(k),
                "inertia": round(float(km.inertia_), 3),
                "silhouette_score": round(sil, 4),
            }
        )
    return pd.DataFrame(rows)


def _derive_cluster_labels_from_stats(cluster_stats: pd.DataFrame) -> dict[int, str]:
    """Assign descriptive names strictly from observed cluster centroid metrics."""
    overall_mean = float(cluster_stats["mean_daily_kwh"].mean())
    overall_cv = float(cluster_stats["cv"].median())
    labels: dict[int, str] = {}
    used_names: set[str] = set()

    for _, row in cluster_stats.iterrows():
        cid = int(row["cluster_id"])
        m_kwh = float(row["mean_daily_kwh"])
        cv = float(row["cv"])
        z_rate = float(row["zero_day_rate"])

        if z_rate >= 0.45 or m_kwh < 1.5:
            base = "Very Low / Intermittent Usage"
        elif cv >= max(overall_cv * 1.35, 0.75):
            base = "Highly Variable Consumption"
        elif m_kwh >= overall_mean * 1.35:
            base = "Consistently High Consumption"
        elif m_kwh <= overall_mean * 0.75:
            base = "Consistently Low Consumption"
        else:
            base = "Moderate Stable Consumption"

        name = base
        suffix = 2
        while name in used_names:
            name = f"{base} ({suffix})"
            suffix += 1
        used_names.add(name)
        labels[cid] = name

    return labels


def fit_consumer_clusters(
    consumer_profiles: pd.DataFrame,
    n_clusters: int = 4,
    random_state: int = 42,
    save_path: str | Path | None = Path("models/gridguard_clustering.joblib"),
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Fit scaled K-Means + 2D PCA and return profiled consumers & cluster summaries."""
    if len(consumer_profiles) < n_clusters:
        raise ValueError(
            f"Cannot fit {n_clusters} clusters on {len(consumer_profiles)} consumers."
        )

    out = consumer_profiles.copy()
    X = np.nan_to_num(out[CLUSTER_FEATURE_COLUMNS].astype(float).to_numpy(), nan=0.0)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    kmeans = KMeans(n_clusters=n_clusters, n_init=20, random_state=random_state)
    out["cluster_id"] = kmeans.fit_predict(X_scaled)
    sil = float(silhouette_score(X_scaled, out["cluster_id"]))

    pca = PCA(n_components=2, random_state=random_state)
    coords = pca.fit_transform(X_scaled)
    out["pca_1"] = coords[:, 0]
    out["pca_2"] = coords[:, 1]

    cluster_stats = (
        out.groupby("cluster_id", observed=True)
        .agg(
            consumer_count=("consumer_id", "count"),
            mean_daily_kwh=("mean_daily_kwh", "mean"),
            std_daily_kwh=("std_daily_kwh", "mean"),
            cv=("cv", "mean"),
            peak_to_avg_ratio=("peak_to_avg_ratio", "mean"),
            unusual_reading_rate=("unusual_reading_rate", "mean"),
            mean_abs_baseline_dev_pct=("mean_abs_baseline_dev_pct", "mean"),
            zero_day_rate=("zero_day_rate", "mean"),
        )
        .reset_index()
    )

    label_map = _derive_cluster_labels_from_stats(cluster_stats)
    out["cluster_label"] = out["cluster_id"].map(label_map)
    cluster_stats["cluster_label"] = cluster_stats["cluster_id"].map(label_map)
    cluster_stats = cluster_stats.sort_values("mean_daily_kwh").reset_index(drop=True)

    artifact = {
        "scaler": scaler,
        "kmeans": kmeans,
        "pca": pca,
        "feature_columns": CLUSTER_FEATURE_COLUMNS,
        "label_map": label_map,
        "n_clusters": int(n_clusters),
        "silhouette_score": round(sil, 4),
        "inertia": round(float(kmeans.inertia_), 3),
        "pca_explained_variance": [round(float(v), 4) for v in pca.explained_variance_ratio_],
    }

    if save_path is not None:
        p = Path(save_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(artifact, p, compress=3)
        logger.info("Saved K-Means clustering model to %s", p)

    return out, cluster_stats, artifact
