"""Page 4: Individual Consumer Investigation for GridGuard."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.components.data_service import GridGuardBundle
from dashboard.components.ui import (
    render_kpi_card,
    render_page_header,
    render_scientific_disclaimer,
    style_figure,
)
from src.risk_scoring import build_flagged_investigation_table


def render(bundle: GridGuardBundle) -> None:
    """Render Page 4: Deep-dive Consumer Investigation by Consumer ID."""
    render_page_header(
        "Consumer Investigation",
        "Inspect historical consumption, rolling baselines, deviations, and flagged timeline for any consumer.",
    )
    render_scientific_disclaimer()

    df = bundle.daily_scored
    consumers = sorted(df["consumer_id"].unique().tolist())

    # Default to consumer with highest count of High/Medium priority flags for immediate insight
    flagged_counts = (
        df[df["risk_priority"].isin(["High priority", "Medium priority"])]
        .groupby("consumer_id", observed=True)
        .size()
        .sort_values(ascending=False)
    )
    default_cid = str(flagged_counts.index[0]) if not flagged_counts.empty else consumers[0]
    default_idx = consumers.index(default_cid) if default_cid in consumers else 0

    selected_cid = st.selectbox(
        "Search / Select Consumer ID",
        options=consumers,
        index=default_idx,
    )

    c_df = df[df["consumer_id"] == selected_cid].sort_values("timestamp").copy()
    cluster_row = bundle.consumer_clusters[
        bundle.consumer_clusters["consumer_id"] == selected_cid
    ]
    cluster_label = (
        str(cluster_row["cluster_label"].iloc[0])
        if not cluster_row.empty and "cluster_label" in cluster_row.columns
        else "Unassigned"
    )
    tariff = (
        str(c_df["tariff_type"].iloc[0])
        if "tariff_type" in c_df.columns and c_df["tariff_type"].notna().any()
        else "N/A"
    )

    flagged_c = c_df[c_df["risk_priority"].isin(["High priority", "Medium priority", "Low priority"])]
    max_risk = float(c_df["risk_score"].max()) if not c_df.empty else 0.0

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("Consumer ID", selected_cid, f"Tariff: {tariff}", tone="lavender", icon="👤")
    with k2:
        render_kpi_card("Behavior Cluster", cluster_label, tone="sky", icon="🧩")
    with k3:
        render_kpi_card("Mean Daily Usage", f"{c_df['total_kwh'].mean():.2f} kWh", f"{len(c_df)} days", tone="mint", icon="⚡")
    with k4:
        render_kpi_card("Flagged Days", f"{len(flagged_c):,}", f"{(len(flagged_c)/max(len(c_df),1))*100:.1f}% of days", tone="apricot", icon="🔍")
    with k5:
        render_kpi_card("Peak Risk Score", f"{max_risk:.1f} / 100", "Heuristic priority", tone="pink", icon="🚩")

    # Consumption + Rolling Baseline + Flagged Markers
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=c_df["timestamp"],
            y=c_df["total_kwh"],
            mode="lines",
            name="Actual Daily kWh",
            line={"color": "#FF7A45", "width": 1.8},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=c_df["timestamp"],
            y=c_df["rolling_14d_mean"],
            mode="lines",
            name="14-Day Rolling Baseline",
            line={"color": "#2DB573", "width": 1.8, "dash": "dash"},
        )
    )
    if not flagged_c.empty:
        fig.add_trace(
            go.Scatter(
                x=flagged_c["timestamp"],
                y=flagged_c["total_kwh"],
                mode="markers",
                name="Flagged Anomalies",
                marker={"color": "#F43F5E", "size": 9, "symbol": "circle-open", "line": {"width": 2}},
                text=flagged_c["risk_priority"],
            )
        )
    fig.update_yaxes(title_text="Daily Consumption (kWh)")
    fig.update_xaxes(title_text="Date")
    st.plotly_chart(
        style_figure(fig, f"Consumption History & Flagged Events — {selected_cid}"),
        width="stretch",
    )

    # Deviation & Risk Score Timeline
    c_left, c_right = st.columns(2)
    with c_left:
        fig_dev = go.Figure()
        fig_dev.add_trace(
            go.Bar(
                x=c_df["timestamp"],
                y=c_df["pct_dev_rolling_14d"],
                marker_color=[
                    "#F43F5E" if v <= -50 else ("#FF925C" if v >= 150 else "#7B61FF")
                    for v in c_df["pct_dev_rolling_14d"]
                ],
                name="% Deviation from Baseline",
            )
        )
        fig_dev.update_yaxes(title_text="% Deviation vs 14-Day Baseline")
        st.plotly_chart(
            style_figure(fig_dev, "Baseline Deviation (%) Over Time"),
            width="stretch",
        )

    with c_right:
        fig_risk = go.Figure()
        fig_risk.add_trace(
            go.Scatter(
                x=c_df["timestamp"],
                y=c_df["risk_score"],
                mode="lines",
                fill="tozeroy",
                line={"color": "#FF7A45", "width": 1.8},
                fillcolor="rgba(255, 122, 69, 0.16)",
                name="Investigation Score",
            )
        )
        fig_risk.add_hline(y=75, line_dash="dot", line_color="#F43F5E", annotation_text="High (75)")
        fig_risk.add_hline(y=50, line_dash="dot", line_color="#FF925C", annotation_text="Medium (50)")
        fig_risk.update_yaxes(title_text="Heuristic Priority Score (0–100)", range=[0, 105])
        st.plotly_chart(
            style_figure(fig_risk, "Historical Anomaly Priority Timeline"),
            width="stretch",
        )

    st.markdown('<div class="gg-section-title">Flagged Observations for This Consumer</div>', unsafe_allow_html=True)
    c_table = build_flagged_investigation_table(c_df)
    if c_table.empty:
        st.success(f"No unusual records flagged for {selected_cid}.")
    else:
        st.dataframe(c_table, width="stretch", hide_index=True)
