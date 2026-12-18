"""GridGuard Streamlit Application Entrypoint.

Launch with:
    streamlit run app.py
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard.components.data_service import (
    GridGuardBundle,
    load_precomputed_bundle,
    process_uploaded_csv,
)
from dashboard.components.ui import load_css
from dashboard.pages import (
    about,
    anomaly_detection,
    consumer_clustering,
    consumer_investigation,
    consumption_analytics,
    model_performance,
    overview,
    reports,
)

st.set_page_config(
    page_title="GridGuard — Energy Anomaly Intelligence",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

load_css()

NAV_PAGES = [
    "Overview",
    "Consumption Analytics",
    "Anomaly Detection",
    "Consumer Investigation",
    "Consumer Clustering",
    "Model Performance",
    "Reports",
    "About GridGuard",
]


def _render_sidebar() -> tuple[str, GridGuardBundle | None]:
    with st.sidebar:
        st.markdown(
            """
            <div style="display:flex; align-items:center; gap:12px; padding:4px 4px 16px 4px;">
                <div style="width:42px; height:42px; background:rgba(255,255,255,0.25); border:1px solid rgba(255,255,255,0.45); border-radius:14px; display:flex; align-items:center; justify-content:center; font-size:1.3rem;">⚡</div>
                <div>
                    <div style="font-family:'Quicksand',sans-serif; font-size:1.35rem; font-weight:700; color:#FFFFFF; line-height:1.1;">GridGuard</div>
                    <div style="font-size:0.74rem; color:rgba(255,255,255,0.88); font-weight:500;">Energy Anomaly Intelligence</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        selected_page = st.radio(
            "Navigation",
            options=NAV_PAGES,
            index=0,
        )

        st.markdown("---")
        st.markdown("**Data Source**")
        data_mode = st.radio(
            "Choose Dataset",
            options=["Default (Low Carbon London)", "Upload Custom CSV"],
            label_visibility="collapsed",
        )

        bundle: GridGuardBundle | None = None
        if data_mode == "Default (Low Carbon London)":
            try:
                bundle = load_precomputed_bundle(".")
            except Exception as exc:
                st.error(f"Could not load precomputed dataset: {exc}")
        else:
            uploaded = st.file_uploader(
                "Upload CSV (`consumer_id`, `timestamp`, `consumption_kwh`)",
                type=["csv"],
            )
            if uploaded is not None:
                try:
                    raw_preview = pd.read_csv(uploaded, low_memory=False)
                    with st.expander("Uploaded File Preview", expanded=False):
                        st.write(f"Rows: {len(raw_preview):,} | Columns: {list(raw_preview.columns)}")
                        st.dataframe(raw_preview.head(5), width="stretch", hide_index=True)

                    with st.spinner("Validating, preprocessing, and scoring uploaded CSV..."):
                        bundle = process_uploaded_csv(
                            raw_preview, file_name=uploaded.name, base_dir="."
                        )
                    st.success("Uploaded dataset processed successfully.")
                except Exception as exc:
                    st.error(f"Invalid or incomplete CSV upload: {exc}")
            else:
                st.info("Upload a CSV file or switch back to the default dataset.")

        st.markdown("---")
        if st.button("Reset Dashboard Filters", width="stretch"):
            for key in list(st.session_state.keys()):
                if key.startswith(("ca_", "rep_")):
                    st.session_state.pop(key, None)
            st.rerun()

    return selected_page, bundle


def main() -> None:
    page, bundle = _render_sidebar()

    if page == "About GridGuard":
        about.render()
        return

    if bundle is None:
        st.warning("No active dataset loaded. Select the default dataset or upload a valid CSV in the sidebar.")
        return

    if page == "Overview":
        overview.render(bundle)
    elif page == "Consumption Analytics":
        consumption_analytics.render(bundle)
    elif page == "Anomaly Detection":
        anomaly_detection.render(bundle)
    elif page == "Consumer Investigation":
        consumer_investigation.render(bundle)
    elif page == "Consumer Clustering":
        consumer_clustering.render(bundle)
    elif page == "Model Performance":
        model_performance.render(bundle)
    elif page == "Reports":
        reports.render(bundle)


if __name__ == "__main__":
    main()
