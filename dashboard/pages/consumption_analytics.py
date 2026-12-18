"""Page 2: Consumption Analytics for GridGuard."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.components.data_service import GridGuardBundle
from dashboard.components.ui import render_kpi_card, render_page_header, style_figure
from src.exploratory_analysis import (
    DAY_ORDER,
    build_plotly_daily_trend,
    build_plotly_distribution,
    build_plotly_hourly_profile,
    build_plotly_monthly_trend,
)


def render(bundle: GridGuardBundle) -> None:
    """Render Page 2: Interactive Consumption Analytics with filters."""
    render_page_header(
        "Consumption Analytics",
        "Explore temporal trends, tariff distributions, hourly curves, and individual consumer histories.",
    )

    df = bundle.daily_scored.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    min_date = df["timestamp"].min().date()
    max_date = df["timestamp"].max().date()
    all_consumers = sorted(df["consumer_id"].unique().tolist())

    # Filter bar with reset button
    with st.expander("Filters", expanded=True):
        f1, f2, f3, f4 = st.columns([2, 2, 1.5, 1])
        with f1:
            date_range = st.date_input(
                "Date Range",
                value=(min_date, max_date),
                min_value=min_date,
                max_value=max_date,
                key="ca_date_range",
            )
        with f2:
            selected_consumers = st.multiselect(
                "Filter Consumers (empty = all)",
                options=all_consumers,
                default=[],
                key="ca_consumers",
            )
        with f3:
            if "tariff_type" in df.columns:
                tariff_opts = ["All"] + sorted(df["tariff_type"].dropna().astype(str).unique().tolist())
                selected_tariff = st.selectbox("Tariff Plan", tariff_opts, key="ca_tariff")
            else:
                selected_tariff = "All"
        with f4:
            st.write("")
            if st.button("Reset Filters", key="ca_reset"):
                for k in ("ca_date_range", "ca_consumers", "ca_tariff"):
                    st.session_state.pop(k, None)
                st.rerun()

    if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
        start_d, end_d = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
        df = df[(df["timestamp"] >= start_d) & (df["timestamp"] <= end_d)]

    if selected_consumers:
        df = df[df["consumer_id"].isin(selected_consumers)]

    if selected_tariff != "All" and "tariff_type" in df.columns:
        df = df[df["tariff_type"].astype(str) == selected_tariff]

    if df.empty:
        st.warning("No records match the selected filters.")
        return

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Filtered Consumers", f"{df['consumer_id'].nunique():,}", tone="lavender", icon="🏠")
    with k2:
        render_kpi_card("Filtered Days", f"{len(df):,}", tone="apricot", icon="📅")
    with k3:
        render_kpi_card("Mean Daily Usage", f"{df['total_kwh'].mean():.2f} kWh", tone="mint", icon="⚡")
    with k4:
        render_kpi_card("Peak Single Day", f"{df['total_kwh'].max():.2f} kWh", tone="pink", icon="📈")

    # Daily & Monthly trends
    c1, c2 = st.columns(2)
    with c1:
        daily_trend = (
            df.groupby("timestamp", observed=True)
            .agg(avg_consumer_kwh=("total_kwh", "mean"))
            .reset_index()
            .sort_values("timestamp")
        )
        daily_trend["rolling_14d_avg"] = daily_trend["avg_consumer_kwh"].rolling(14, min_periods=1).mean()
        st.plotly_chart(build_plotly_daily_trend(daily_trend), width="stretch")

    with c2:
        df_m = df.copy()
        df_m["year_month"] = df_m["timestamp"].dt.to_period("M").astype(str)
        monthly = (
            df_m.groupby("year_month", observed=True)
            .agg(
                active_consumers=("consumer_id", "nunique"),
                total_kwh=("total_kwh", "sum"),
                avg_daily_kwh=("total_kwh", "mean"),
            )
            .reset_index()
            .sort_values("year_month")
        )
        st.plotly_chart(build_plotly_monthly_trend(monthly), width="stretch")

    # Distribution & Day-of-week profile
    c3, c4 = st.columns(2)
    with c3:
        st.plotly_chart(build_plotly_distribution(df), width="stretch")

    with c4:
        df_w = df.copy()
        df_w["day_name"] = df_w["timestamp"].dt.day_name()
        df_w["day_type"] = np.where(df_w["timestamp"].dt.dayofweek >= 5, "Weekend", "Weekday")
        wk = (
            df_w.groupby(["day_name", "day_type"], observed=True)["total_kwh"]
            .mean()
            .reset_index()
        )
        wk["day_name"] = pd.Categorical(wk["day_name"], categories=DAY_ORDER, ordered=True)
        wk = wk.sort_values("day_name")
        fig_wk = px.bar(
            wk,
            x="day_name",
            y="total_kwh",
            color="day_type",
            color_discrete_map={"Weekday": "#7B61FF", "Weekend": "#FF7A45"},
        )
        fig_wk.update_xaxes(title_text="Day of Week")
        fig_wk.update_yaxes(title_text="Mean Daily kWh")
        st.plotly_chart(style_figure(fig_wk, "Weekly Consumption Profile"), width="stretch")

    # Hourly pattern (if sub-daily cleaned data is available)
    if bundle.clean_interval is not None and not bundle.clean_interval.empty:
        sub_cids = set(df["consumer_id"].unique())
        sub_hh = bundle.clean_interval[
            bundle.clean_interval["consumer_id"].astype(str).isin(sub_cids)
        ][["timestamp", "consumption_kwh"]].copy()
        if not sub_hh.empty:
            sub_hh["timestamp"] = pd.to_datetime(sub_hh["timestamp"])
            sub_hh["hour"] = sub_hh["timestamp"].dt.hour
            sub_hh["day_type"] = np.where(sub_hh["timestamp"].dt.dayofweek >= 5, "Weekend", "Weekday")
            sub_hh["consumption_kwh"] = sub_hh["consumption_kwh"].astype(float)
            hp = (
                sub_hh.groupby(["hour", "day_type"], observed=True)["consumption_kwh"]
                .mean()
                .reset_index()
                .rename(columns={"consumption_kwh": "mean_kwh"})
                .sort_values(["day_type", "hour"])
            )
            st.plotly_chart(build_plotly_hourly_profile(hp), width="stretch")

    # Consumer comparison & individual inspection
    st.markdown('<div class="gg-section-title">Consumer Comparison & History Explorer</div>', unsafe_allow_html=True)
    cons_comp = (
        df.groupby("consumer_id", observed=True)["total_kwh"]
        .agg(mean_daily_kwh="mean", std_daily_kwh="std", max_daily_kwh="max")
        .reset_index()
        .sort_values("mean_daily_kwh", ascending=False)
    )
    fig_comp = px.bar(
        cons_comp.head(20),
        x="consumer_id",
        y="mean_daily_kwh",
        error_y="std_daily_kwh",
        color_discrete_sequence=["#FF925C"],
    )
    fig_comp.update_xaxes(title_text="Consumer ID (Top 20 by Mean Usage)", tickangle=-35)
    fig_comp.update_yaxes(title_text="Mean Daily kWh (+/- 1 Std)")
    st.plotly_chart(style_figure(fig_comp, "Top Consumers Comparison"), width="stretch")

    chosen_cid = st.selectbox(
        "Inspect Individual Consumer Consumption History",
        options=sorted(df["consumer_id"].unique().tolist()),
        key="ca_single_consumer",
    )
    c_hist = df[df["consumer_id"] == chosen_cid].sort_values("timestamp")
    fig_c = px.line(
        c_hist,
        x="timestamp",
        y=["total_kwh", "rolling_14d_mean"],
        color_discrete_map={"total_kwh": "#FF7A45", "rolling_14d_mean": "#2DB573"},
    )
    fig_c.update_yaxes(title_text="Daily kWh")
    st.plotly_chart(
        style_figure(fig_c, f"Historical Daily Consumption — {chosen_cid}"),
        width="stretch",
    )
