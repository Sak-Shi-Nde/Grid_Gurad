"""Page 3: Interactive Anomaly Detection Explorer for GridGuard."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.components.data_service import GridGuardBundle
from dashboard.components.ui import (
    render_kpi_card,
    render_page_header,
    render_scientific_disclaimer,
    style_figure,
)
from src.ml_detection import predict_ml_anomalies, summarize_ml_detections
from src.risk_scoring import build_flagged_investigation_table, score_anomaly_risk
from src.statistical_detection import (
    StatisticalThresholds,
    run_statistical_detection,
)


def render(bundle: GridGuardBundle) -> None:
    """Render Page 3: Algorithm selection, live thresholds, comparison, and explanations."""
    render_page_header(
        "Anomaly Detection Explorer",
        "Compare Statistical and Machine Learning detectors with interactive sensitivity controls.",
    )
    render_scientific_disclaimer()

    df = bundle.daily_scored.copy()

    # Interactive Controls
    ctrl1, ctrl2, ctrl3, ctrl4 = st.columns(4)
    with ctrl1:
        algo_choice = st.selectbox(
            "Detection View / Algorithm",
            [
                "All Combined (Risk Heuristic)",
                "Isolation Forest",
                "Local Outlier Factor",
                "One-Class SVM",
                "Causal Z-Score",
                "Causal IQR",
                "Historical Baseline",
            ],
        )
    with ctrl2:
        ml_contamination = st.slider(
            "ML Contamination Rate",
            min_value=0.01,
            max_value=0.15,
            value=0.03,
            step=0.01,
        )
    with ctrl3:
        z_thresh = st.slider(
            "Z-Score Threshold (|z|)",
            min_value=2.0,
            max_value=4.5,
            value=3.0,
            step=0.25,
        )
    with ctrl4:
        drop_thresh = st.slider(
            "Baseline Drop Threshold (%)",
            min_value=-85,
            max_value=-30,
            value=-50,
            step=5,
        )

    # Recompute dynamically only if thresholds differ from defaults
    using_custom = (ml_contamination != 0.03) or (z_thresh != 3.0) or (drop_thresh != -50)
    if using_custom:
        with st.spinner("Re-scoring records with custom detection thresholds..."):
            stat_cfg = StatisticalThresholds(
                zscore_threshold=float(z_thresh),
                baseline_drop_pct=float(drop_thresh),
            )
            df_stat = run_statistical_detection(df, thresholds=stat_cfg)
            df_ml = predict_ml_anomalies(
                df_stat,
                pipeline=bundle.ml_pipeline,
                custom_contamination=float(ml_contamination),
            )
            df = score_anomaly_risk(df_ml)

    flag_col_map = {
        "All Combined (Risk Heuristic)": None,
        "Isolation Forest": "iforest_anomaly",
        "Local Outlier Factor": "lof_anomaly",
        "One-Class SVM": "ocsvm_anomaly",
        "Causal Z-Score": "zscore_anomaly",
        "Causal IQR": "iqr_anomaly",
        "Historical Baseline": "baseline_anomaly",
    }
    selected_col = flag_col_map[algo_choice]
    if selected_col is None:
        is_flagged = df["risk_priority"].isin(["High priority", "Medium priority", "Low priority"])
    else:
        is_flagged = df[selected_col].astype(bool)

    df_view = df.copy()
    df_view["detected_status"] = is_flagged.map({True: "Flagged", False: "Normal"})

    k1, k2, k3 = st.columns(3)
    with k1:
        render_kpi_card("Flagged Records", f"{int(is_flagged.sum()):,}", algo_choice, tone="pink", icon="🚩")
    with k2:
        render_kpi_card("Affected Consumers", f"{df_view.loc[is_flagged, 'consumer_id'].nunique():,}", tone="lavender", icon="🏠")
    with k3:
        mean_anom = float(df_view.loc[is_flagged, "total_kwh"].mean()) if is_flagged.any() else 0.0
        render_kpi_card("Mean kWh (Flagged)", f"{mean_anom:.2f} kWh", tone="apricot", icon="⚡")

    # Scatter comparison + Normal vs Abnormal Boxplot
    c_left, c_right = st.columns([1.6, 1])
    with c_left:
        sample_df = df_view
        if len(sample_df) > 12000:
            flagged_part = sample_df[is_flagged]
            normal_part = sample_df[~is_flagged].sample(
                n=min(8000, int((~is_flagged).sum())), random_state=42
            )
            sample_df = pd.concat([flagged_part, normal_part], ignore_index=True)

        fig_sc = px.scatter(
            sample_df,
            x="rolling_14d_mean",
            y="total_kwh",
            color="detected_status",
            hover_data=["consumer_id", "timestamp", "risk_score", "deviation_pct"],
            color_discrete_map={"Normal": "rgba(123, 97, 255, 0.30)", "Flagged": "#F43F5E"},
            opacity=0.78,
        )
        fig_sc.update_xaxes(title_text="14-Day Historical Baseline (kWh)")
        fig_sc.update_yaxes(title_text="Actual Daily Consumption (kWh)")
        st.plotly_chart(
            style_figure(fig_sc, f"Actual vs Baseline Consumption ({algo_choice})"),
            width="stretch",
        )

    with c_right:
        fig_box = px.box(
            sample_df,
            x="detected_status",
            y="total_kwh",
            color="detected_status",
            color_discrete_map={"Normal": "#2DB573", "Flagged": "#F43F5E"},
        )
        fig_box.update_layout(showlegend=False)
        fig_box.update_xaxes(title_text="Status")
        fig_box.update_yaxes(title_text="Daily kWh")
        st.plotly_chart(
            style_figure(fig_box, "Normal vs Abnormal Consumption Distribution"),
            width="stretch",
        )

    # Cross-Algorithm Comparison
    st.markdown('<div class="gg-section-title">Cross-Algorithm Detection Comparison</div>', unsafe_allow_html=True)
    ml_comp = summarize_ml_detections(df)
    stat_rows = pd.DataFrame(
        [
            {"algorithm": "Causal Z-Score", "flagged_count": int(df["zscore_anomaly"].sum())},
            {"algorithm": "Causal IQR", "flagged_count": int(df["iqr_anomaly"].sum())},
            {"algorithm": "Historical Baseline", "flagged_count": int(df["baseline_anomaly"].sum())},
        ]
    )
    all_comp = pd.concat(
        [stat_rows, ml_comp[["algorithm", "flagged_count"]]], ignore_index=True
    )
    fig_comp = px.bar(
        all_comp,
        x="algorithm",
        y="flagged_count",
        color="algorithm",
        color_discrete_sequence=["#7B61FF", "#FF925C", "#FF7A45", "#2DB573", "#F43F5E", "#F59E0B"],
    )
    fig_comp.update_layout(showlegend=False)
    fig_comp.update_xaxes(title_text="Detector")
    fig_comp.update_yaxes(title_text="Flagged Consumer-Days")
    st.plotly_chart(style_figure(fig_comp, "Detections by Algorithm"), width="stretch")

    # Detailed Flagged Records Table + Explanation Inspector
    st.markdown('<div class="gg-section-title">Flagged Records & Detection Explanation Inspector</div>', unsafe_allow_html=True)
    flagged_tbl = build_flagged_investigation_table(df_view[is_flagged] if selected_col else df_view)
    if flagged_tbl.empty:
        st.info("No records flagged under the selected algorithm and thresholds.")
    else:
        st.dataframe(flagged_tbl.head(200), width="stretch", hide_index=True)

        idx_choice = st.selectbox(
            "Select a Flagged Record to Inspect Explanation",
            options=list(range(min(50, len(flagged_tbl)))),
            format_func=lambda i: (
                f"{flagged_tbl.loc[i, 'consumer_id']} | "
                f"{pd.Timestamp(flagged_tbl.loc[i, 'timestamp']).strftime('%Y-%m-%d')} | "
                f"Risk {flagged_tbl.loc[i, 'risk_score']} ({flagged_tbl.loc[i, 'risk_priority']})"
            ),
        )
        row = flagged_tbl.loc[idx_choice]
        st.markdown(
            f"""
            <div class="gg-detail-card">
                <div class="gg-kpi-label">Selected Anomaly Explanation — {row['consumer_id']} ({pd.Timestamp(row['timestamp']).strftime('%Y-%m-%d')})</div>
                <p style="margin:0.3rem 0; color:#45424A;"><strong>Priority:</strong> {row['risk_priority']} (Score: {row['risk_score']} / 100 — heuristic, not theft probability)</p>
                <p style="margin:0.3rem 0; color:#7E7887;"><strong>Actual vs Baseline:</strong> {row['actual_kwh']} kWh vs {row['expected_baseline_kwh']} kWh ({row['deviation_pct']}% deviation)</p>
                <p style="margin:0.3rem 0; color:#7E7887;"><strong>Detectors Triggered:</strong> {row['flagged_by']}</p>
                <p style="margin:0.35rem 0 0 0; color:#FF7A45; font-weight:600;"><strong>Explanation:</strong> {row['explanation']}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
