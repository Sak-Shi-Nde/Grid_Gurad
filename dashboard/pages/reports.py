"""Page 7: Report Generation & CSV Exports for GridGuard."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from dashboard.components.data_service import GridGuardBundle
from dashboard.components.ui import render_page_header
from src.exploratory_analysis import compute_consumer_summary
from src.ml_detection import summarize_ml_detections
from src.risk_scoring import (
    RISK_PRIORITY_ORDER,
    build_flagged_investigation_table,
    summarize_risk_priorities,
)


def render(bundle: GridGuardBundle) -> None:
    """Render Page 7: Filterable report exports (CSV / JSON)."""
    render_page_header(
        "Reports & Data Export",
        "Filter investigation queues by date or priority and export clean analytical summaries.",
    )

    df = bundle.daily_scored.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    min_d = df["timestamp"].min().date()
    max_d = df["timestamp"].max().date()

    c1, c2 = st.columns(2)
    with c1:
        date_range = st.date_input(
            "Report Date Range",
            value=(min_d, max_d),
            min_value=min_d,
            max_value=max_d,
            key="rep_date",
        )
    with c2:
        selected_priorities = st.multiselect(
            "Priorities to Include in Flagged Queue",
            options=["High priority", "Medium priority", "Low priority"],
            default=["High priority", "Medium priority", "Low priority"],
            key="rep_prio",
        )

    if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
        start_d, end_d = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
        df = df[(df["timestamp"] >= start_d) & (df["timestamp"] <= end_d)]

    if df.empty:
        st.warning("No records in the selected date range.")
        return

    flagged_all = build_flagged_investigation_table(df)
    if selected_priorities:
        flagged_export = flagged_all[flagged_all["risk_priority"].isin(selected_priorities)]
    else:
        flagged_export = flagged_all

    consumer_summary = compute_consumer_summary(df)
    ml_comp = summarize_ml_detections(df)
    prio_summary = summarize_risk_priorities(df)

    # Priority Summary Table
    st.markdown('<div class="gg-section-title">Investigation Priority Breakdown</div>', unsafe_allow_html=True)
    prio_df = pd.DataFrame(
        [
            {"Priority": k, "Record Count": prio_summary["priority_counts"].get(k, 0)}
            for k in RISK_PRIORITY_ORDER
        ]
    )
    st.dataframe(prio_df, width="stretch", hide_index=True)

    # Download buttons row
    d1, d2, d3, d4 = st.columns(4)
    with d1:
        st.download_button(
            label=f"Flagged Records CSV ({len(flagged_export):,})",
            data=flagged_export.to_csv(index=False).encode("utf-8"),
            file_name="gridguard_flagged_records.csv",
            mime="text/csv",
            width="stretch",
        )
    with d2:
        st.download_button(
            label=f"Consumer Summary CSV ({len(consumer_summary):,})",
            data=consumer_summary.to_csv(index=False).encode("utf-8"),
            file_name="gridguard_consumer_summary.csv",
            mime="text/csv",
            width="stretch",
        )
    with d3:
        st.download_button(
            label="Model Comparison CSV",
            data=ml_comp.to_csv(index=False).encode("utf-8"),
            file_name="gridguard_model_comparison.csv",
            mime="text/csv",
            width="stretch",
        )
    with d4:
        st.download_button(
            label="Priority Summary JSON",
            data=json.dumps(prio_summary, indent=2).encode("utf-8"),
            file_name="gridguard_priority_summary.json",
            mime="application/json",
            width="stretch",
        )

    st.markdown('<div class="gg-section-title">Preview: Flagged Records Export</div>', unsafe_allow_html=True)
    st.dataframe(flagged_export.head(100), width="stretch", hide_index=True)
