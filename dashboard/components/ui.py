"""Reusable UI components and warm FocusMate-inspired styling helpers for GridGuard."""

from __future__ import annotations

from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

from src.exploratory_analysis import apply_plotly_dark_style


def load_css(css_path: Path = Path("dashboard/styles/theme.css")) -> None:
    """Inject custom GridGuard warm coral & cream CSS into the Streamlit page."""
    if css_path.exists():
        st.markdown(
            f"<style>{css_path.read_text(encoding='utf-8')}</style>",
            unsafe_allow_html=True,
        )


def render_page_header(title: str, subtitle: str, badge_text: str = "Live Analytics") -> None:
    """Render a clean rounded topbar card matching WT_Project's header style."""
    st.markdown(
        f"""
        <div class="gg-topbar">
            <div>
                <div class="gg-topbar-title">{title}</div>
                <div class="gg-topbar-sub">{subtitle}</div>
            </div>
            <div class="gg-pill-badge">{badge_text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_hero_banner(
    title: str,
    subtitle: str,
    chip_title: str,
    chip_value: str,
) -> None:
    """Render a warm peach-coral welcome banner with a frosted glass summary chip."""
    st.markdown(
        f"""
        <div class="gg-hero-banner">
            <div>
                <div class="gg-hero-title">{title}</div>
                <p class="gg-hero-sub">{subtitle}</p>
            </div>
            <div class="gg-hero-chip">
                <div style="font-size:0.75rem; font-weight:700; opacity:0.9; text-transform:uppercase; letter-spacing:0.04em;">{chip_title}</div>
                <div style="font-size:1.35rem; font-weight:800; margin-top:2px;">{chip_value}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    subtext: str = "",
    tone: str = "lavender",
    icon: str = "⚡",
) -> None:
    """Render a pastel metric card with a white rounded icon container."""
    delta_html = f'<div class="gg-kpi-delta">{subtext}</div>' if subtext else ""
    st.markdown(
        f"""
        <div class="gg-kpi-card {tone}">
            <div class="gg-kpi-icon">{icon}</div>
            <div>
                <div class="gg-kpi-label">{label}</div>
                <div class="gg-kpi-value">{value}</div>
                {delta_html}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_scientific_disclaimer() -> None:
    """Display the core scientific constraint banner in soft mint."""
    st.markdown(
        """
        <div class="gg-disclaimer">
            <strong>Scientific Constraint:</strong> Flagged records indicate unusual
            consumption behavior and require further verification. They do
            <strong>not</strong> establish electricity theft.
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_figure(fig: go.Figure, title: str) -> go.Figure:
    """Apply consistent warm white-card Plotly styling."""
    return apply_plotly_dark_style(fig, title)
