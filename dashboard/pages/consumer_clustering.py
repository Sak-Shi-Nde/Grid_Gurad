"""Page 5: Consumer Behavior Clustering for GridGuard."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from dashboard.components.data_service import GridGuardBundle
from dashboard.components.ui import render_kpi_card, render_page_header, style_figure
from src.clustering import HIGH_CONSUMPTION_NOTE, fit_consumer_clusters


def render(bundle: GridGuardBundle) -> None:
    """Render Page 5: K-Means consumer groups, PCA scatter, and cluster profiling."""
    render_page_header(
        "Consumer Behavior Clustering",
        "Group households by consumption scale, variability, peak ratio, and unusual frequency.",
    )

    profiles = bundle.consumer_clusters.copy()
    if len(profiles) < 3:
        st.warning("At least 3 consumers are required for K-Means clustering.")
        return

    max_k = min(7, len(profiles) - 1)
    default_k = 4 if 4 <= max_k else max_k
    k_choice = st.slider("Number of Clusters (k)", min_value=2, max_value=max_k, value=default_k)

    # Re-fit dynamically when user changes k from precomputed
    if "cluster_id" not in profiles.columns or int(profiles["cluster_id"].nunique()) != k_choice:
        profiles, cluster_stats, artifact = fit_consumer_clusters(
            profiles, n_clusters=k_choice, save_path=None
        )
        sil_val = artifact["silhouette_score"]
    else:
        cluster_stats = bundle.cluster_stats
        if cluster_stats.empty:
            _, cluster_stats, artifact = fit_consumer_clusters(
                profiles, n_clusters=k_choice, save_path=None
            )
            sil_val = artifact["silhouette_score"]
        else:
            sil_row = bundle.k_eval[bundle.k_eval["k"] == k_choice] if not bundle.k_eval.empty else None
            sil_val = float(sil_row["silhouette_score"].iloc[0]) if sil_row is not None and not sil_row.empty else 0.0

    k1, k2, k3 = st.columns(3)
    with k1:
        render_kpi_card("Active Clusters (k)", f"{k_choice}", tone="lavender", icon="🧩")
    with k2:
        render_kpi_card("Consumers Profiled", f"{len(profiles):,}", tone="apricot", icon="🏠")
    with k3:
        render_kpi_card("Silhouette Score", f"{sil_val:.4f}", "Higher = tighter separation", tone="mint", icon="✨")

    st.markdown(
        f'<div class="gg-disclaimer"><strong>Analytical Principle:</strong> {HIGH_CONSUMPTION_NOTE}</div>',
        unsafe_allow_html=True,
    )

    # PCA Scatter + Mean vs CV Scatter
    c1, c2 = st.columns(2)
    with c1:
        fig_pca = px.scatter(
            profiles,
            x="pca_1",
            y="pca_2",
            color="cluster_label",
            size="mean_daily_kwh",
            hover_data=["consumer_id", "mean_daily_kwh", "cv", "unusual_reading_rate"],
        )
        fig_pca.update_xaxes(title_text="PCA Component 1")
        fig_pca.update_yaxes(title_text="PCA Component 2")
        st.plotly_chart(
            style_figure(fig_pca, "Consumer Segments in 2D PCA Space"),
            width="stretch",
        )

    with c2:
        fig_cv = px.scatter(
            profiles,
            x="mean_daily_kwh",
            y="cv",
            color="cluster_label",
            hover_data=["consumer_id", "peak_to_avg_ratio", "zero_day_rate"],
        )
        fig_cv.update_xaxes(title_text="Mean Daily Consumption (kWh)")
        fig_cv.update_yaxes(title_text="Coefficient of Variation (Std / Mean)")
        st.plotly_chart(
            style_figure(fig_cv, "Mean Consumption vs. Behavioral Variability"),
            width="stretch",
        )

    # Cluster Distribution + Elbow/Silhouette if available
    c3, c4 = st.columns(2)
    with c3:
        fig_cnt = px.bar(
            cluster_stats,
            x="cluster_label",
            y="consumer_count",
            color="cluster_label",
            text="consumer_count",
        )
        fig_cnt.update_layout(showlegend=False)
        fig_cnt.update_xaxes(title_text="Derived Cluster Group")
        fig_cnt.update_yaxes(title_text="Consumers")
        st.plotly_chart(
            style_figure(fig_cnt, "Consumer Count per Cluster"),
            width="stretch",
        )

    with c4:
        if not bundle.k_eval.empty:
            fig_sil = px.line(
                bundle.k_eval,
                x="k",
                y="silhouette_score",
                markers=True,
                color_discrete_sequence=["#2DB573"],
            )
            fig_sil.update_xaxes(title_text="Number of Clusters (k)", dtick=1)
            fig_sil.update_yaxes(title_text="Silhouette Score")
            st.plotly_chart(
                style_figure(fig_sil, "Silhouette Score Across k"),
                width="stretch",
            )

    st.markdown('<div class="gg-section-title">Cluster Characteristics Summary (Derived from Actual Statistics)</div>', unsafe_allow_html=True)
    st.dataframe(cluster_stats.round(4), width="stretch", hide_index=True)

    st.markdown('<div class="gg-section-title">Consumer Cluster Assignments</div>', unsafe_allow_html=True)
    display_cols = [
        c
        for c in [
            "consumer_id",
            "cluster_label",
            "mean_daily_kwh",
            "std_daily_kwh",
            "cv",
            "peak_to_avg_ratio",
            "unusual_reading_rate",
            "zero_day_rate",
        ]
        if c in profiles.columns
    ]
    st.dataframe(profiles[display_cols].round(4), width="stretch", hide_index=True)
