"""Exploratory Data Analysis utilities (Module C) for GridGuard.

Provides reusable statistical summaries, consumer-level behavioral profiling,
static Matplotlib/Seaborn figure exporters, and interactive Plotly chart builders
covering all 12 GridGuard analytical questions.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns

logger = logging.getLogger(__name__)

# UK meteorological seasons mapping by month number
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

DAY_ORDER = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]
SEASON_ORDER = ["Winter", "Spring", "Summer", "Autumn"]

# Cohesive warm light palette matching GridGuard FocusMate UI
GRIDGUARD_THEME = {
    "bg_primary": "#FFF9F5",
    "bg_card": "#FFFFFF",
    "accent_blue": "#FF7A45",
    "accent_cyan": "#7B61FF",
    "accent_amber": "#F59E0B",
    "accent_red": "#F43F5E",
    "accent_green": "#2DB573",
    "text_primary": "#45424A",
    "grid_color": "rgba(126, 120, 135, 0.14)",
}


def apply_plotly_dark_style(fig: go.Figure, title: str) -> go.Figure:
    """Apply consistent GridGuard warm light card styling to a Plotly figure."""
    fig.update_layout(
        title={"text": title, "font": {"size": 15, "color": GRIDGUARD_THEME["text_primary"]}},
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFDFB",
        font={"color": GRIDGUARD_THEME["text_primary"], "family": "Plus Jakarta Sans, sans-serif"},
        xaxis={"gridcolor": GRIDGUARD_THEME["grid_color"], "zerolinecolor": GRIDGUARD_THEME["grid_color"]},
        yaxis={"gridcolor": GRIDGUARD_THEME["grid_color"], "zerolinecolor": GRIDGUARD_THEME["grid_color"]},
        margin={"l": 45, "r": 25, "t": 52, "b": 42},
        legend={"bgcolor": "rgba(255, 255, 255, 0.85)"},
    )
    return fig


def compute_consumer_summary(daily_df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-consumer consumption, variability, and unusual-repeat metrics."""
    if daily_df.empty:
        raise ValueError("daily_df cannot be empty.")

    df = daily_df.copy()
    df["total_kwh"] = df["total_kwh"].astype(float)
    df = df.sort_values(["consumer_id", "timestamp"])

    # Per-consumer baseline stats to detect repeated high spikes & severe drops
    stats = df.groupby("consumer_id", observed=True)["total_kwh"].agg(
        days_observed="count",
        total_consumption_kwh="sum",
        mean_daily_kwh="mean",
        median_daily_kwh="median",
        std_daily_kwh="std",
        min_daily_kwh="min",
        max_daily_kwh="max",
    )
    stats["std_daily_kwh"] = stats["std_daily_kwh"].fillna(0.0)
    stats["cv"] = np.where(
        stats["mean_daily_kwh"] > 1e-6,
        stats["std_daily_kwh"] / stats["mean_daily_kwh"],
        0.0,
    )

    zero_stats = df.groupby("consumer_id", observed=True).agg(
        zero_interval_count=("zero_readings", "sum"),
        total_valid_readings=("valid_readings", "sum"),
        zero_full_days=("total_kwh", lambda s: int((s <= 1e-6).sum())),
    )
    stats = stats.join(zero_stats)
    stats["zero_reading_pct"] = np.where(
        stats["total_valid_readings"] > 0,
        (stats["zero_interval_count"] / stats["total_valid_readings"]) * 100.0,
        0.0,
    )

    # Repeated unusual days relative to each consumer's own distribution
    merged = df.merge(
        stats[["mean_daily_kwh", "std_daily_kwh", "median_daily_kwh"]],
        on="consumer_id",
        how="left",
    )
    merged["is_spike_day"] = merged["total_kwh"] > (
        merged["mean_daily_kwh"] + 2.0 * merged["std_daily_kwh"]
    )
    merged["is_drop_day"] = (merged["median_daily_kwh"] > 0.5) & (
        merged["total_kwh"] < 0.25 * merged["median_daily_kwh"]
    )
    repeat_counts = merged.groupby("consumer_id", observed=True).agg(
        repeated_spike_days=("is_spike_day", "sum"),
        repeated_drop_days=("is_drop_day", "sum"),
    )
    stats = stats.join(repeat_counts)
    stats["repeated_unusual_days"] = (
        stats["repeated_spike_days"] + stats["repeated_drop_days"]
    )

    if "tariff_type" in df.columns:
        tariffs = df.groupby("consumer_id", observed=True)["tariff_type"].first()
        stats = stats.join(tariffs)

    return stats.reset_index()


def compute_temporal_profiles(
    clean_df: pd.DataFrame,
    daily_df: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Compute all temporal, seasonal, sudden-change, and correlation summaries."""
    daily = daily_df.copy()
    daily["timestamp"] = pd.to_datetime(daily["timestamp"])
    daily["total_kwh"] = daily["total_kwh"].astype(float)
    daily["day_of_week"] = daily["timestamp"].dt.day_name()
    daily["is_weekend"] = daily["timestamp"].dt.dayofweek >= 5
    daily["year_month"] = daily["timestamp"].dt.to_period("M").astype(str)
    daily["month"] = daily["timestamp"].dt.month
    daily["season"] = daily["month"].map(MONTH_TO_SEASON)

    # 1. Daily grid-wide trend
    daily_trend = (
        daily.groupby("timestamp", observed=True)
        .agg(
            active_consumers=("consumer_id", "nunique"),
            grid_total_kwh=("total_kwh", "sum"),
            avg_consumer_kwh=("total_kwh", "mean"),
            median_consumer_kwh=("total_kwh", "median"),
        )
        .reset_index()
        .sort_values("timestamp")
    )
    daily_trend["rolling_14d_avg"] = (
        daily_trend["avg_consumer_kwh"].rolling(14, min_periods=1).mean()
    )

    # 2. Weekly pattern
    weekly_profile = (
        daily.groupby(["day_of_week", "is_weekend"], observed=True)["total_kwh"]
        .agg(mean_kwh="mean", median_kwh="median", std_kwh="std", count="count")
        .reset_index()
    )
    weekly_profile["day_of_week"] = pd.Categorical(
        weekly_profile["day_of_week"], categories=DAY_ORDER, ordered=True
    )
    weekly_profile = weekly_profile.sort_values("day_of_week").reset_index(drop=True)

    # 3. Monthly trend
    monthly_trend = (
        daily.groupby("year_month", observed=True)
        .agg(
            active_consumers=("consumer_id", "nunique"),
            total_kwh=("total_kwh", "sum"),
            avg_daily_kwh=("total_kwh", "mean"),
        )
        .reset_index()
        .sort_values("year_month")
    )

    # 4. Seasonal profile
    seasonal_profile = (
        daily.groupby("season", observed=True)["total_kwh"]
        .agg(mean_kwh="mean", median_kwh="median", std_kwh="std", count="count")
        .reset_index()
    )
    seasonal_profile["season"] = pd.Categorical(
        seasonal_profile["season"], categories=SEASON_ORDER, ordered=True
    )
    seasonal_profile = seasonal_profile.sort_values("season").reset_index(drop=True)

    # 5. Hourly pattern from half-hourly cleaned data
    hourly_df = clean_df[["timestamp", "consumption_kwh"]].copy()
    if "tariff_type" in clean_df.columns:
        hourly_df["tariff_type"] = clean_df["tariff_type"]
    hourly_df["timestamp"] = pd.to_datetime(hourly_df["timestamp"])
    hourly_df["hour"] = hourly_df["timestamp"].dt.hour
    hourly_df["day_type"] = np.where(
        hourly_df["timestamp"].dt.dayofweek >= 5, "Weekend", "Weekday"
    )
    hourly_df["consumption_kwh"] = hourly_df["consumption_kwh"].astype(float)

    hourly_profile = (
        hourly_df.groupby(["hour", "day_type"], observed=True)["consumption_kwh"]
        .agg(mean_kwh="mean", median_kwh="median", p95_kwh=lambda s: float(np.nanpercentile(s.dropna(), 95)) if s.notna().any() else 0.0)
        .reset_index()
        .sort_values(["day_type", "hour"])
    )

    # 6. Sudden day-over-day changes per consumer
    daily_sorted = daily.sort_values(["consumer_id", "timestamp"]).copy()
    daily_sorted["prev_total_kwh"] = daily_sorted.groupby("consumer_id", observed=True)[
        "total_kwh"
    ].shift(1)
    daily_sorted["pct_change"] = np.where(
        daily_sorted["prev_total_kwh"] > 0.5,
        ((daily_sorted["total_kwh"] - daily_sorted["prev_total_kwh"]) / daily_sorted["prev_total_kwh"]) * 100.0,
        np.nan,
    )
    sudden_changes = daily_sorted[
        daily_sorted["pct_change"].notna()
        & ((daily_sorted["pct_change"] <= -70.0) | (daily_sorted["pct_change"] >= 200.0))
    ][["consumer_id", "timestamp", "prev_total_kwh", "total_kwh", "pct_change"]].copy()

    # 7. Numeric correlation matrix across daily operational metrics
    corr_cols = [
        c
        for c in [
            "total_kwh",
            "mean_kwh",
            "std_kwh",
            "min_kwh",
            "max_kwh",
            "valid_readings",
            "zero_readings",
            "month",
        ]
        if c in daily.columns
    ]
    corr_matrix = daily[corr_cols].astype(float).corr()

    return {
        "daily_trend": daily_trend,
        "weekly_profile": weekly_profile,
        "monthly_trend": monthly_trend,
        "seasonal_profile": seasonal_profile,
        "hourly_profile": hourly_profile,
        "sudden_changes": sudden_changes,
        "correlation_matrix": corr_matrix,
    }


def save_static_eda_suite(
    clean_df: pd.DataFrame,
    daily_df: pd.DataFrame,
    output_dir: str | Path = Path("outputs/figures"),
) -> dict[str, Any]:
    """Generate and save all 12 static Matplotlib/Seaborn EDA figures and return key findings."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    profiles = compute_temporal_profiles(clean_df, daily_df)
    consumer_summary = compute_consumer_summary(daily_df)

    valid_hh = clean_df["consumption_kwh"].dropna().astype(float)
    daily_vals = daily_df["total_kwh"].astype(float)

    # 1. Overall electricity consumption distribution
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    clipped_hh = valid_hh.clip(upper=float(valid_hh.quantile(0.99)))
    sns.histplot(clipped_hh, bins=60, kde=True, color="#0284C7", ax=axes[0])
    axes[0].axvline(float(valid_hh.mean()), color="#EF4444", linestyle="--", label=f"Mean: {valid_hh.mean():.3f}")
    axes[0].axvline(float(valid_hh.median()), color="#10B981", linestyle="-", label=f"Median: {valid_hh.median():.3f}")
    axes[0].set_title("1a. Half-Hourly Consumption Distribution (<=99th pct)")
    axes[0].set_xlabel("Consumption (kWh / 30 min)")
    axes[0].legend()

    sns.histplot(np.log1p(daily_vals), bins=50, kde=True, color="#1D4ED8", ax=axes[1])
    axes[1].set_title("1b. Log-Transformed Daily Consumption Distribution")
    axes[1].set_xlabel("log(1 + Daily Total kWh)")
    fig.tight_layout()
    fig.savefig(out_dir / "01_consumption_distribution.png", dpi=150)
    plt.close(fig)

    # 2. Daily electricity consumption trends
    dt_df = profiles["daily_trend"]
    fig, ax = plt.subplots(figsize=(13, 4.8))
    ax.plot(dt_df["timestamp"], dt_df["avg_consumer_kwh"], color="#93C5FD", alpha=0.6, label="Daily Avg / Consumer")
    ax.plot(dt_df["timestamp"], dt_df["rolling_14d_avg"], color="#1D4ED8", linewidth=2.2, label="14-Day Rolling Mean")
    ax.set_title("2. Daily Average Household Consumption Trend (2011–2014)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Mean Daily kWh per Consumer")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "02_daily_trends.png", dpi=150)
    plt.close(fig)

    # 3. Weekly consumption patterns
    wp = profiles["weekly_profile"]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    palette = ["#2563EB" if not w else "#F59E0B" for w in wp["is_weekend"]]
    sns.barplot(data=wp, x="day_of_week", y="mean_kwh", palette=palette, hue="day_of_week", legend=False, ax=ax)
    ax.set_title("3. Weekly Consumption Pattern (Weekday vs Weekend)")
    ax.set_xlabel("Day of Week")
    ax.set_ylabel("Mean Daily Consumption (kWh)")
    fig.tight_layout()
    fig.savefig(out_dir / "03_weekly_patterns.png", dpi=150)
    plt.close(fig)

    # 4. Monthly consumption trends
    mt = profiles["monthly_trend"]
    fig, ax = plt.subplots(figsize=(13, 4.8))
    ax.plot(mt["year_month"], mt["avg_daily_kwh"], marker="o", color="#0284C7", linewidth=2)
    ax.set_title("4. Monthly Average Daily Consumption Trend")
    ax.set_xlabel("Year-Month")
    ax.set_ylabel("Mean Daily kWh per Consumer")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(out_dir / "04_monthly_trends.png", dpi=150)
    plt.close(fig)

    # 5. Consumer-wise consumption distribution
    cs_sorted = consumer_summary.sort_values("mean_daily_kwh", ascending=False)
    fig, ax = plt.subplots(figsize=(12, 4.8))
    if "tariff_type" in cs_sorted.columns:
        sns.boxplot(data=cs_sorted, x="tariff_type", y="mean_daily_kwh", hue="tariff_type", legend=False, palette="Blues", ax=ax)
        ax.set_title("5. Consumer-Wise Mean Daily Consumption by Tariff Type")
        ax.set_xlabel("Tariff Plan")
    else:
        sns.histplot(cs_sorted["mean_daily_kwh"], bins=25, kde=True, ax=ax)
        ax.set_title("5. Distribution of Consumer-Wise Mean Daily Consumption")
    ax.set_ylabel("Mean Daily Consumption (kWh)")
    fig.tight_layout()
    fig.savefig(out_dir / "05_consumer_distribution.png", dpi=150)
    plt.close(fig)

    # 6. Hourly usage patterns
    hp = profiles["hourly_profile"]
    fig, ax = plt.subplots(figsize=(11, 4.8))
    sns.lineplot(data=hp, x="hour", y="mean_kwh", hue="day_type", marker="o", linewidth=2.2, ax=ax)
    ax.set_xticks(range(0, 24, 2))
    ax.set_title("6. Hourly Load Profile: Weekday vs Weekend")
    ax.set_xlabel("Hour of Day (0–23)")
    ax.set_ylabel("Mean Consumption (kWh / 30 min)")
    fig.tight_layout()
    fig.savefig(out_dir / "06_hourly_patterns.png", dpi=150)
    plt.close(fig)

    # 7. Seasonal consumption changes
    sp = profiles["seasonal_profile"]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    sns.barplot(data=sp, x="season", y="mean_kwh", hue="season", legend=False, palette="coolwarm_r", ax=ax)
    ax.set_title("7. Seasonal Daily Consumption Changes")
    ax.set_xlabel("Season")
    ax.set_ylabel("Mean Daily Consumption (kWh)")
    fig.tight_layout()
    fig.savefig(out_dir / "07_seasonal_changes.png", dpi=150)
    plt.close(fig)

    # 8. Sudden consumption drops and spikes (example consumer with highest extreme jumps)
    sc = profiles["sudden_changes"]
    fig, ax = plt.subplots(figsize=(12, 4.8))
    if not sc.empty:
        top_cid = sc["consumer_id"].value_counts().index[0]
        sub = daily_df[daily_df["consumer_id"] == top_cid].sort_values("timestamp").copy()
        ax.plot(sub["timestamp"], sub["total_kwh"], color="#38BDF8", linewidth=1.2, label=f"{top_cid} Daily kWh")
        sub_events = sc[sc["consumer_id"] == top_cid]
        drops = sub_events[sub_events["pct_change"] <= -70.0]
        spikes = sub_events[sub_events["pct_change"] >= 200.0]
        ax.scatter(drops["timestamp"], drops["total_kwh"], color="#EF4444", s=40, zorder=5, label="Sudden Drop (<=-70%)")
        ax.scatter(spikes["timestamp"], spikes["total_kwh"], color="#F59E0B", s=40, zorder=5, label="Sudden Spike (>=+200%)")
        ax.set_title(f"8. Sudden Consumption Drops & Spikes Example ({top_cid})")
        ax.legend()
    else:
        ax.set_title("8. Sudden Consumption Drops & Spikes (None Exceeding Threshold)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Daily Consumption (kWh)")
    fig.tight_layout()
    fig.savefig(out_dir / "08_sudden_drops_spikes.png", dpi=150)
    plt.close(fig)

    # 9. Correlation heatmap
    corr = profiles["correlation_matrix"]
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, square=True, ax=ax)
    ax.set_title("9. Correlation Matrix of Daily Consumption Variables")
    fig.tight_layout()
    fig.savefig(out_dir / "09_correlation_heatmap.png", dpi=150)
    plt.close(fig)

    # 10. High-variance consumers
    top_var = consumer_summary.sort_values("cv", ascending=False).head(15)
    fig, ax = plt.subplots(figsize=(11, 5))
    sns.barplot(data=top_var, y="consumer_id", x="cv", color="#F59E0B", ax=ax)
    ax.set_title("10. Top 15 High-Variance Consumers (Coefficient of Variation)")
    ax.set_xlabel("Coefficient of Variation (Std / Mean)")
    ax.set_ylabel("Consumer ID")
    fig.tight_layout()
    fig.savefig(out_dir / "10_high_variance_consumers.png", dpi=150)
    plt.close(fig)

    # 11. Low-consumption consumers
    low_cons = consumer_summary.sort_values("mean_daily_kwh", ascending=True).head(15)
    fig, ax = plt.subplots(figsize=(11, 5))
    sns.barplot(data=low_cons, y="consumer_id", x="mean_daily_kwh", color="#10B981", ax=ax)
    ax.set_title("11. Bottom 15 Low-Consumption Consumers (Mean Daily kWh)")
    ax.set_xlabel("Mean Daily Consumption (kWh)")
    ax.set_ylabel("Consumer ID")
    fig.tight_layout()
    fig.savefig(out_dir / "11_low_consumption_consumers.png", dpi=150)
    plt.close(fig)

    # 12. Repeated unusual consumption patterns
    rep = consumer_summary.sort_values("repeated_unusual_days", ascending=False).head(15)
    fig, ax = plt.subplots(figsize=(11, 5))
    rep_melt = rep.melt(
        id_vars="consumer_id",
        value_vars=["repeated_spike_days", "repeated_drop_days"],
        var_name="pattern_type",
        value_name="days",
    )
    sns.barplot(data=rep_melt, y="consumer_id", x="days", hue="pattern_type", ax=ax)
    ax.set_title("12. Top 15 Consumers with Repeated Unusual Consumption Days")
    ax.set_xlabel("Number of Unusual Days")
    ax.set_ylabel("Consumer ID")
    fig.tight_layout()
    fig.savefig(out_dir / "12_repeated_unusual_patterns.png", dpi=150)
    plt.close(fig)

    return {
        "figures_saved": 12,
        "consumer_count": int(len(consumer_summary)),
        "mean_daily_kwh_across_consumers": round(float(consumer_summary["mean_daily_kwh"].mean()), 3),
        "median_daily_kwh_across_consumers": round(float(consumer_summary["mean_daily_kwh"].median()), 3),
        "peak_hour_weekday": int(
            profiles["hourly_profile"][profiles["hourly_profile"]["day_type"] == "Weekday"]
            .sort_values("mean_kwh", ascending=False)
            .iloc[0]["hour"]
        ),
        "peak_season": str(
            profiles["seasonal_profile"].sort_values("mean_kwh", ascending=False).iloc[0]["season"]
        ),
        "trough_season": str(
            profiles["seasonal_profile"].sort_values("mean_kwh", ascending=True).iloc[0]["season"]
        ),
        "sudden_change_events": int(len(sc)),
        "top_cv_consumer": str(top_var.iloc[0]["consumer_id"]),
        "top_cv_value": round(float(top_var.iloc[0]["cv"]), 3),
    }


def build_plotly_daily_trend(daily_trend_df: pd.DataFrame) -> go.Figure:
    """Create interactive Plotly daily consumption trend chart."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=daily_trend_df["timestamp"],
            y=daily_trend_df["avg_consumer_kwh"],
            mode="lines",
            name="Daily Avg / Consumer",
            line={"color": "rgba(255, 146, 92, 0.45)", "width": 1.3},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=daily_trend_df["timestamp"],
            y=daily_trend_df["rolling_14d_avg"],
            mode="lines",
            name="14-Day Rolling Avg",
            line={"color": "#FF7A45", "width": 2.6},
        )
    )
    fig.update_yaxes(title_text="kWh / Consumer / Day")
    fig.update_xaxes(title_text="Date")
    return apply_plotly_dark_style(fig, "Daily Average Household Electricity Consumption")


def build_plotly_hourly_profile(hourly_profile_df: pd.DataFrame) -> go.Figure:
    """Create interactive Plotly hourly weekday vs weekend load curve."""
    fig = px.line(
        hourly_profile_df,
        x="hour",
        y="mean_kwh",
        color="day_type",
        markers=True,
        color_discrete_map={"Weekday": "#7B61FF", "Weekend": "#FF7A45"},
    )
    fig.update_xaxes(title_text="Hour of Day (0–23)", dtick=2)
    fig.update_yaxes(title_text="Mean kWh / 30 min")
    return apply_plotly_dark_style(fig, "Hourly Load Profile (Weekday vs Weekend)")


def build_plotly_monthly_trend(monthly_df: pd.DataFrame) -> go.Figure:
    """Create interactive Plotly monthly consumption bar/line chart."""
    fig = px.bar(
        monthly_df,
        x="year_month",
        y="total_kwh",
        hover_data=["active_consumers", "avg_daily_kwh"],
        color_discrete_sequence=["#7B61FF"],
    )
    fig.update_xaxes(title_text="Month", tickangle=-45)
    fig.update_yaxes(title_text="Total Grid Consumption (kWh)")
    return apply_plotly_dark_style(fig, "Monthly Total Electricity Consumption")


def build_plotly_distribution(daily_df: pd.DataFrame) -> go.Figure:
    """Create interactive Plotly distribution of daily household consumption."""
    clipped = daily_df["total_kwh"].astype(float).clip(upper=float(daily_df["total_kwh"].quantile(0.99)))
    fig = px.histogram(
        x=clipped,
        nbins=50,
        color_discrete_sequence=["#FF925C"],
    )
    fig.update_xaxes(title_text="Daily Consumption (kWh, clipped at 99th pct)")
    fig.update_yaxes(title_text="Consumer-Day Count")
    return apply_plotly_dark_style(fig, "Daily Consumption Distribution")
