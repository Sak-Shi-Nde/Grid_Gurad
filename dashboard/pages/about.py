"""Page 8: About GridGuard — Methodology, Dataset & Scientific Integrity."""

from __future__ import annotations

import streamlit as st

from dashboard.components.ui import render_page_header, render_scientific_disclaimer
from src.risk_scoring import SCORING_METHODOLOGY_NOTE


def render() -> None:
    """Render Page 8: Project overview, methodology, and attribution."""
    render_page_header(
        "About GridGuard",
        "Intelligent Electricity Theft & Abnormal Consumption Detection System",
    )
    render_scientific_disclaimer()

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### Problem & Analytical Scope")
        st.write(
            "Electricity distribution utilities lose revenue to unauthorized bypasses, "
            "meter tampering, hardware malfunctions, and unbilled irregular consumption. "
            "GridGuard analyzes historical smart-meter time series to surface abnormal patterns "
            "and rank cases for human field inspection."
        )
        st.markdown("### Data Pipeline")
        st.markdown(
            "- **Module A & B:** Schema validation, duplicate cleanup, `'Null'` sentinel detection, "
            "and extreme-value preservation.\n"
            "- **Module C:** 12-dimension Exploratory Data Analysis across hourly, daily, weekly, monthly, and seasonal scales.\n"
            "- **Module D:** Leakage-free (`shift(1)`) rolling, expanding, lag, and behavioral features.\n"
            "- **Module E & F:** Statistical (Z-Score, IQR, Rolling Baseline) + ML (Isolation Forest, LOF, One-Class SVM).\n"
            "- **Module G, H & I:** K-Means behavioral clustering, 0–100 priority heuristic, and synthetic benchmark validation."
        )

    with col2:
        st.markdown("### Dataset Source & License")
        st.write(
            "Primary reference data is sourced from the **Low Carbon London (LCL) SmartMeter "
            "Energy Consumption Dataset** published by UK Power Networks on the London Datastore "
            "under the **Creative Commons Attribution 4.0 (CC BY 4.0)** license."
        )
        st.markdown("### Investigation Priority Heuristic")
        st.info(SCORING_METHODOLOGY_NOTE)
        st.markdown("### Behavior Categories")
        st.markdown(
            "- **Normal consumption:** Matches consumer's historical baseline.\n"
            "- **Unusual consumption:** Statistically or behaviorally divergent; requires context check.\n"
            "- **Potential meter malfunction:** Prolonged near-zero flatlining or missing-data bursts.\n"
            "- **Potential unauthorized consumption:** Severe sustained drop from an active baseline flagged across multiple detectors.\n"
            "- **Insufficient data:** Cold-start period (`< 7` prior days)."
        )
