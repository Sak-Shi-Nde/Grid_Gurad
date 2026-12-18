"""Page 6: Model Performance & Validation Methodology for GridGuard."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.components.data_service import GridGuardBundle
from dashboard.components.ui import render_page_header, style_figure
from src.evaluation import UNSUPERVISED_EVALUATION_LIMITATIONS
from src.ml_detection import ML_METHOD_NOTES, summarize_ml_detections
from src.statistical_detection import STATISTICAL_METHOD_NOTES


def render(bundle: GridGuardBundle) -> None:
    """Render Page 6: Model architectures, synthetic benchmark metrics, and limitations."""
    render_page_header(
        "Model Performance & Validation",
        "Scientific validation without fabricated accuracy: synthetic anomaly benchmarks, chronological stability, and limitations.",
    )

    st.markdown(
        """
        <div class="gg-warning-box">
            <strong>Validation Transparency:</strong> Real Low Carbon London smart-meter records
            have <strong>no verified electricity theft labels</strong>. GridGuard never fabricates
            real-world accuracy; supervised Precision, Recall, F1, ROC-AUC, and PR-AUC are computed
            exclusively on the separate <code>data/synthetic/</code> anomaly benchmark.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Model Config & Live Detection Summary
    st.markdown('<div class="gg-section-title">Active ML Pipeline Configuration</div>', unsafe_allow_html=True)
    cfg = bundle.ml_pipeline.get("config", {})
    c1, c2 = st.columns([1.2, 1.8])
    with c1:
        cfg_df = pd.DataFrame(
            [{"Parameter": k, "Value": str(v)} for k, v in cfg.items()]
        )
        cfg_df.loc[len(cfg_df)] = {
            "Parameter": "train_cutoff_timestamp",
            "Value": str(bundle.ml_pipeline.get("train_cutoff_timestamp", "N/A")),
        }
        st.dataframe(cfg_df, width="stretch", hide_index=True)

    with c2:
        ml_live = summarize_ml_detections(bundle.daily_scored)
        st.dataframe(ml_live, width="stretch", hide_index=True)

    # Synthetic Benchmark Metrics
    if bundle.synthetic_metrics is not None and not bundle.synthetic_metrics.empty:
        st.markdown('<div class="gg-section-title">Controlled Synthetic Anomaly Benchmark (data/synthetic/)</div>', unsafe_allow_html=True)
        st.dataframe(bundle.synthetic_metrics, width="stretch", hide_index=True)

        m_long = bundle.synthetic_metrics.melt(
            id_vars="method",
            value_vars=["precision", "recall", "f1_score"],
            var_name="Metric",
            value_name="Score",
        )
        fig_m = px.bar(
            m_long,
            x="method",
            y="Score",
            color="Metric",
            barmode="group",
            color_discrete_map={
                "precision": "#7B61FF",
                "recall": "#2DB573",
                "f1_score": "#FF7A45",
            },
        )
        fig_m.update_xaxes(title_text="Detection Method", tickangle=-20)
        fig_m.update_yaxes(title_text="Score (0–1)", range=[0, 1.08])
        st.plotly_chart(
            style_figure(fig_m, "Synthetic Benchmark: Precision vs Recall vs F1-Score"),
            width="stretch",
        )

    if bundle.synthetic_scenario_recall is not None and not bundle.synthetic_scenario_recall.empty:
        st.markdown('<div class="gg-section-title">Recall by Injected Fault / Tampering Scenario</div>', unsafe_allow_html=True)
        st.dataframe(bundle.synthetic_scenario_recall, width="stretch", hide_index=True)

    if bundle.synthetic_curves:
        roc_col, pr_col = st.columns(2)
        with roc_col:
            fig_roc = go.Figure()
            for mname, cdata in bundle.synthetic_curves.items():
                fig_roc.add_trace(
                    go.Scatter(x=cdata["fpr"], y=cdata["tpr"], mode="lines", name=mname)
                )
            fig_roc.add_trace(
                go.Scatter(
                    x=[0, 1], y=[0, 1], mode="lines", name="Random", line={"dash": "dash", "color": "#64748B"}
                )
            )
            fig_roc.update_xaxes(title_text="False Positive Rate")
            fig_roc.update_yaxes(title_text="True Positive Rate (Recall)")
            st.plotly_chart(
                style_figure(fig_roc, "ROC Curves (Synthetic Benchmark)"),
                width="stretch",
            )
        with pr_col:
            fig_pr = go.Figure()
            for mname, cdata in bundle.synthetic_curves.items():
                fig_pr.add_trace(
                    go.Scatter(x=cdata["pr_recall"], y=cdata["pr_precision"], mode="lines", name=mname)
                )
            fig_pr.update_xaxes(title_text="Recall")
            fig_pr.update_yaxes(title_text="Precision")
            st.plotly_chart(
                style_figure(fig_pr, "Precision-Recall Curves (Synthetic Benchmark)"),
                width="stretch",
            )

    # Chronological Stability & Sensitivity
    col_s1, col_s2 = st.columns(2)
    with col_s1:
        if bundle.chronological_stability is not None and not bundle.chronological_stability.empty:
            st.markdown('<div class="gg-section-title">Chronological Train vs Test Stability (%)</div>', unsafe_allow_html=True)
            st.dataframe(bundle.chronological_stability, width="stretch", hide_index=True)

    with col_s2:
        if bundle.sensitivity_analysis is not None and not bundle.sensitivity_analysis.empty:
            st.markdown('<div class="gg-section-title">Contamination Threshold Sensitivity</div>', unsafe_allow_html=True)
            fig_sens = px.line(
                bundle.sensitivity_analysis,
                x="contamination",
                y=["iforest_flagged", "lof_flagged", "ocsvm_flagged", "all_3_ml_agree"],
                markers=True,
            )
            fig_sens.update_xaxes(title_text="Contamination Rate")
            fig_sens.update_yaxes(title_text="Flagged Records")
            st.plotly_chart(
                style_figure(fig_sens, "Alert Volume Sensitivity to Contamination"),
                width="stretch",
            )

    # Algorithm Explanations & Limitations
    st.markdown('<div class="gg-section-title">Algorithm Concepts & Trade-Offs</div>', unsafe_allow_html=True)
    for name, info in {**STATISTICAL_METHOD_NOTES, **ML_METHOD_NOTES}.items():
        with st.expander(name.replace("_", " ").title()):
            for k, v in info.items():
                st.write(f"**{k.title()}:** {v}")

    st.markdown('<div class="gg-section-title">Evaluation Limitations</div>', unsafe_allow_html=True)
    st.info(UNSUPERVISED_EVALUATION_LIMITATIONS)
