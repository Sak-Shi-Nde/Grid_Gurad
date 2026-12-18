"""Machine Learning anomaly detection pipeline (Module F) for GridGuard.

Implements, compares, and persists three unsupervised anomaly detectors:
1. Isolation Forest
2. Local Outlier Factor (novelty=True for unseen/uploaded data scoring)
3. One-Class SVM (RBF kernel)

Uses chronological train/evaluation splitting and fits StandardScaler strictly
on historical training records to prevent data leakage.
"""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from src.feature_engineering import ML_FEATURE_COLUMNS

logger = logging.getLogger(__name__)


ML_METHOD_NOTES: dict[str, dict[str, str]] = {
    "isolation_forest": {
        "concept": (
            "Builds an ensemble of random partition trees; anomalies require fewer "
            "random splits to isolate, yielding shorter average path lengths."
        ),
        "hyperparameters": "n_estimators (tree count), contamination (expected anomaly fraction), max_samples.",
        "advantages": "Scales linearly O(n log n), handles high dimensions, robust to feature scaling.",
        "limitations": "Axis-aligned splits can miss subtle local density anomalies in curved manifolds.",
    },
    "local_outlier_factor": {
        "concept": (
            "Compares each point's local k-nearest-neighbor density against the "
            "densities of its neighbors; points in sparser neighborhoods score as outliers."
        ),
        "hyperparameters": "n_neighbors (local neighborhood size k), contamination, novelty=True.",
        "advantages": "Excels at detecting local anomalies across clusters of varying consumption density.",
        "limitations": "Requires feature scaling; query runtime grows with training reference size.",
    },
    "one_class_svm": {
        "concept": (
            "Learns a tight non-linear boundary (RBF kernel) enclosing normal "
            "training observations in high-dimensional feature space."
        ),
        "hyperparameters": "nu (upper bound on training outliers), gamma (RBF kernel width), kernel='rbf'.",
        "advantages": "Captures complex non-linear normal consumption boundaries.",
        "limitations": "Sensitive to feature scaling and O(n^2)-O(n^3) training complexity on huge datasets.",
    },
}


@dataclass(frozen=True)
class MLDetectionConfig:
    """Hyperparameters and split settings for Module F unsupervised models."""

    contamination: float = 0.03
    if_n_estimators: int = 150
    lof_n_neighbors: int = 25
    ocsvm_nu: float = 0.03
    ocsvm_gamma: str = "scale"
    max_svm_train_samples: int = 8000
    max_lof_train_samples: int = 20000
    train_fraction: float = 0.70
    random_state: int = 42


def _prepare_feature_matrix(
    df_features: pd.DataFrame,
    feature_columns: list[str],
) -> np.ndarray:
    """Extract finite float64 matrix for ML algorithms."""
    missing = [c for c in feature_columns if c not in df_features.columns]
    if missing:
        raise ValueError(f"Missing required ML feature columns: {missing}")
    matrix = df_features[feature_columns].astype(float).to_numpy()
    return np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)


def train_ml_models(
    df_features: pd.DataFrame,
    feature_columns: list[str] | None = None,
    config: MLDetectionConfig | None = None,
    save_pipeline_path: str | Path | None = Path("models/gridguard_ml_pipeline.joblib"),
) -> dict[str, Any]:
    """Train scaler + IsolationForest + LOF + OneClassSVM on chronological training split.

    Only records with ``has_sufficient_history == True`` (when available) and
    chronologically earlier than the split cutoff are used to fit the scaler
    and detectors, avoiding future leakage into baseline estimation.
    """
    if df_features.empty:
        raise ValueError("df_features cannot be empty.")

    cfg = config or MLDetectionConfig()
    cols = list(feature_columns or ML_FEATURE_COLUMNS)

    eligible_mask = (
        df_features["has_sufficient_history"].astype(bool)
        if "has_sufficient_history" in df_features.columns
        else pd.Series(True, index=df_features.index)
    )
    eligible = df_features.loc[eligible_mask].copy()
    if len(eligible) < 20:
        raise ValueError("Not enough records with sufficient history to train ML models.")

    eligible["timestamp"] = pd.to_datetime(eligible["timestamp"])
    cutoff_ts = eligible["timestamp"].quantile(cfg.train_fraction)
    train_df = eligible[eligible["timestamp"] <= cutoff_ts]
    if len(train_df) < 15:
        train_df = eligible

    X_train_raw = _prepare_feature_matrix(train_df, cols)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw)

    rng = np.random.default_rng(cfg.random_state)
    timings: dict[str, float] = {}

    # 1. Isolation Forest
    t0 = time.perf_counter()
    iforest = IsolationForest(
        n_estimators=cfg.if_n_estimators,
        contamination=cfg.contamination,
        random_state=cfg.random_state,
        n_jobs=-1,
    )
    iforest.fit(X_train_scaled)
    timings["isolation_forest_fit_sec"] = round(time.perf_counter() - t0, 3)

    # 2. Local Outlier Factor (novelty=True for scoring unseen records)
    t0 = time.perf_counter()
    if len(X_train_scaled) > cfg.max_lof_train_samples:
        lof_idx = rng.choice(len(X_train_scaled), size=cfg.max_lof_train_samples, replace=False)
        X_lof = X_train_scaled[lof_idx]
    else:
        X_lof = X_train_scaled
    n_neighbors = min(cfg.lof_n_neighbors, max(2, len(X_lof) - 1))
    lof = LocalOutlierFactor(
        n_neighbors=n_neighbors,
        contamination=cfg.contamination,
        novelty=True,
        n_jobs=-1,
    )
    lof.fit(X_lof)
    timings["lof_fit_sec"] = round(time.perf_counter() - t0, 3)

    # 3. One-Class SVM (bounded training subset for tractable O(n^2) scaling)
    t0 = time.perf_counter()
    if len(X_train_scaled) > cfg.max_svm_train_samples:
        svm_idx = rng.choice(len(X_train_scaled), size=cfg.max_svm_train_samples, replace=False)
        X_svm = X_train_scaled[svm_idx]
    else:
        X_svm = X_train_scaled
    ocsvm = OneClassSVM(
        kernel="rbf",
        nu=cfg.ocsvm_nu,
        gamma=cfg.ocsvm_gamma,
    )
    ocsvm.fit(X_svm)
    timings["ocsvm_fit_sec"] = round(time.perf_counter() - t0, 3)

    pipeline: dict[str, Any] = {
        "scaler": scaler,
        "models": {
            "isolation_forest": iforest,
            "local_outlier_factor": lof,
            "one_class_svm": ocsvm,
        },
        "feature_columns": cols,
        "config": asdict(cfg),
        "train_cutoff_timestamp": str(cutoff_ts),
        "train_row_count": int(len(train_df)),
        "lof_fit_row_count": int(len(X_lof)),
        "ocsvm_fit_row_count": int(len(X_svm)),
        "timings": timings,
    }

    if save_pipeline_path is not None:
        out_path = Path(save_pipeline_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipeline, out_path, compress=3)
        logger.info("Saved ML anomaly detection pipeline to %s", out_path)

    return pipeline


def predict_ml_anomalies(
    df_features: pd.DataFrame,
    pipeline: dict[str, Any] | None = None,
    pipeline_path: str | Path = Path("models/gridguard_ml_pipeline.joblib"),
    custom_contamination: float | None = None,
) -> pd.DataFrame:
    """Run all 3 saved ML models on ``df_features`` and return labels + scores.

    Higher continuous scores always indicate *more anomalous* behavior
    (negated sklearn ``decision_function``). Cold-start rows without sufficient
    history are left unflagged to prevent false alarms.
    """
    if pipeline is None:
        path = Path(pipeline_path)
        if not path.exists():
            raise FileNotFoundError(f"Saved ML pipeline not found: {path}")
        pipeline = joblib.load(path)

    cols: list[str] = pipeline["feature_columns"]
    scaler: StandardScaler = pipeline["scaler"]
    models: dict[str, Any] = pipeline["models"]

    out = df_features.copy()
    eligible_mask = (
        out["has_sufficient_history"].astype(bool).to_numpy()
        if "has_sufficient_history" in out.columns
        else np.ones(len(out), dtype=bool)
    )

    X_raw = _prepare_feature_matrix(out, cols)
    X_scaled = scaler.transform(X_raw)

    model_map = [
        ("isolation_forest", "iforest"),
        ("local_outlier_factor", "lof"),
        ("one_class_svm", "ocsvm"),
    ]

    for model_key, prefix in model_map:
        model = models[model_key]
        # Negate decision_function so positive values = more anomalous
        raw_scores = -model.decision_function(X_scaled)
        if custom_contamination is not None and eligible_mask.any():
            if not 0.001 <= custom_contamination <= 0.45:
                raise ValueError("custom_contamination must be between 0.001 and 0.45.")
            cutoff = float(np.quantile(raw_scores[eligible_mask], 1.0 - custom_contamination))
            flags = eligible_mask & (raw_scores >= cutoff)
        else:
            preds = model.predict(X_scaled)
            flags = eligible_mask & (preds == -1)

        out[f"{prefix}_score"] = np.where(eligible_mask, raw_scores, 0.0)
        out[f"{prefix}_anomaly"] = flags

    out["ml_votes"] = (
        out["iforest_anomaly"].astype(int)
        + out["lof_anomaly"].astype(int)
        + out["ocsvm_anomaly"].astype(int)
    )

    # Normalized percentile-like anomaly index in [0, 1] across the three models
    norm_scores = []
    for _, prefix in model_map:
        s = out[f"{prefix}_score"].to_numpy(dtype=float)
        if eligible_mask.any():
            lo = float(np.percentile(s[eligible_mask], 1))
            hi = float(np.percentile(s[eligible_mask], 99))
            denom = max(hi - lo, 1e-9)
            scaled_s = np.clip((s - lo) / denom, 0.0, 1.0)
        else:
            scaled_s = np.zeros_like(s)
        norm_scores.append(np.where(eligible_mask, scaled_s, 0.0))

    out["ml_consensus_score"] = np.mean(norm_scores, axis=0)
    return out


def summarize_ml_detections(df_ml: pd.DataFrame) -> pd.DataFrame:
    """Create a comparison table across Isolation Forest, LOF, and One-Class SVM."""
    eligible = (
        df_ml[df_ml["has_sufficient_history"].astype(bool)]
        if "has_sufficient_history" in df_ml.columns
        else df_ml
    )
    n = max(len(eligible), 1)
    rows = []
    for label, flag_col, score_col in [
        ("Isolation Forest", "iforest_anomaly", "iforest_score"),
        ("Local Outlier Factor", "lof_anomaly", "lof_score"),
        ("One-Class SVM", "ocsvm_anomaly", "ocsvm_score"),
    ]:
        flagged = eligible[flag_col].astype(bool)
        rows.append(
            {
                "algorithm": label,
                "flagged_count": int(flagged.sum()),
                "flagged_pct": round(float(flagged.mean() * 100.0), 3),
                "unique_consumers_flagged": int(
                    eligible.loc[flagged, "consumer_id"].nunique()
                ),
                "mean_anomaly_score": round(float(eligible[score_col].mean()), 4),
                "p95_anomaly_score": round(float(eligible[score_col].quantile(0.95)), 4),
                "mean_kwh_when_flagged": round(
                    float(eligible.loc[flagged, "total_kwh"].mean()), 3
                )
                if flagged.any()
                else 0.0,
            }
        )
    return pd.DataFrame(rows)
