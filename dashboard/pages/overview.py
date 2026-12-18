"""Page 1: Overview Dashboard for GridGuard."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.components.data_service import GridGuardBundle
from dashboard.components.ui import (
    render_hero_banner,
    render_kpi_card,
    render_page_header,
    render_scientific_disclaimer,
    style_figure,
)
from src.exploratory_analysis import (
    build_plotly_daily_trend,
    build_plotly_monthly_trend,
)
from src.risk_scoring import RISK_PRIORITY_ORDER, build_flagged_investigation_table


def render(bundle: GridGuardBundle) -> None:
    """Render Page 1: Executive Overview KPIs and distributions."""
    df = bundle.daily_scored
    total_consumers = int(df["consumer_id"].nunique())
    total_kwh = float(df["total_kwh"].sum())
    avg_kwh = float(df["total_kwh"].mean())
    flagged_mask = df["risk_priority"].isin(["High priority", "Medium priority", "Low priority"])
    detected_count = int(flagged_mask.sum())
    high_priority_count = int((df["risk_priority"] == "High priority").sum())
    flagged_pct = (detected_count / len(df)) * 100.0 if len(df) else 0.0

    render_page_header(
        "GridGuard Overview",
        f"Active Dataset: {bundle.source_name}",
        badge_text=f"{total_consumers:,} Smart Meters",
    )

    render_hero_banner(
        "Grid Intelligence & Anomaly Overview",
        "Monitoring historical household load curves to surface unusual behavior and rank field inspections.",
        chip_title="High-Priority Queue",
        chip_value=f"{high_priority_count:,} Cases",
    )

    render_scientific_disclaimer()

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    with c1:
        render_kpi_card("Total Consumers", f"{total_consumers:,}", "Monitored meters", tone="lavender", icon="🏠")
    with c2:
        render_kpi_card("Total Usage", f"{total_kwh / 1000.0:,.1f} MWh", f"{total_kwh:,.0f} kWh", tone="apricot", icon="⚡")
    with c3:
        render_kpi_card("Avg Daily Usage", f"{avg_kwh:.2f} kWh", "Per consumer-day", tone="mint", icon="📊")
    with c4:
        render_kpi_card("Flagged Days", f"{detected_count:,}", "Low / Med / High", tone="peach", icon="🔍")
    with c5:
        render_kpi_card("High Priority", f"{high_priority_count:,}", "Immediate review", tone="pink", icon="🚩")
    with c6:
        render_kpi_card("Flagged Share", f"{flagged_pct:.2f}%", f"of {len(df):,} days", tone="sky", icon="📈")

    col_left, col_right = st.columns([2, 1])

    with col_left:
        daily_trend = (
            df.groupby("timestamp", observed=True)
            .agg(avg_consumer_kwh=("total_kwh", "mean"))
            .reset_index()
            .sort_values("timestamp")
        )
        daily_trend["rolling_14d_avg"] = (
            daily_trend["avg_consumer_kwh"].rolling(14, min_periods=1).mean()
        )
        st.plotly_chart(build_plotly_daily_trend(daily_trend), width="stretch")

    with col_right:
        norm_vs_anom = pd.DataFrame(
            {
                "Status": ["Normal", "Flagged Anomaly", "Insufficient Data"],
                "Count": [
                    int((df["risk_priority"] == "Normal").sum()),
                    detected_count,
                    int((df["risk_priority"] == "Insufficient data").sum()),
                ],
            }
        )
        fig_status = px.pie(
            norm_vs_anom,
            names="Status",
            values="Count",
            hole=0.55,
            color="Status",
            color_discrete_map={
                "Normal": "#2DB573",
                "Flagged Anomaly": "#F43F5E",
                "Insufficient Data": "#CBD5E1",
            },
        )
        st.plotly_chart(
            style_figure(fig_status, "Normal vs Anomalous Record Split"),
            width="stretch",
        )

    col_m, col_p = st.columns(2)

    with col_m:
        m_df = df.copy()
        m_df["year_month"] = pd.to_datetime(m_df["timestamp"]).dt.to_period("M").astype(str)
        monthly = (
            m_df.groupby("year_month", observed=True)
            .agg(
                active_consumers=("consumer_id", "nunique"),
                total_kwh=("total_kwh", "sum"),
                avg_daily_kwh=("total_kwh", "mean"),
            )
            .reset_index()
            .sort_values("year_month")
        )
        st.plotly_chart(build_plotly_monthly_trend(monthly), width="stretch")

    with col_p:
        prio_counts = (
            df["risk_priority"]
            .value_counts()
            .reindex(RISK_PRIORITY_ORDER, fill_value=0)
            .reset_index()
        )
        prio_counts.columns = ["Priority", "Records"]
        fig_prio = px.bar(
            prio_counts,
            x="Priority",
            y="Records",
            color="Priority",
            color_discrete_map={
                "High priority": "#F43F5E",
                "Medium priority": "#FF925C",
                "Low priority": "#7B61FF",
                "Normal": "#2DB573",
                "Insufficient data": "#CBD5E1",
            },
        )
        fig_prio.update_layout(showlegend=False)
        st.plotly_chart(
            style_figure(fig_prio, "Investigation Priority Distribution"),
            width="stretch",
        )

    st.markdown('<div class="gg-section-title">Recent & Top-Priority Flagged Observations</div>', unsafe_allow_html=True)
    flagged_tbl = build_flagged_investigation_table(df)
    if flagged_tbl.empty:
        st.info("No anomalous records flagged in the active dataset.")
    else:
        st.dataframe(flagged_tbl.head(15), width="stretch", hide_index=True)
