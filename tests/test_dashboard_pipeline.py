"""Tests for Streamlit uploaded CSV pipeline and all 8 app.py pages."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from dashboard.components.data_service import process_uploaded_csv


def test_process_uploaded_csv_valid_and_invalid_inputs() -> None:
    rng = np.random.default_rng(11)
    dates = pd.date_range("2013-01-01", periods=30, freq="D")
    frames = []
    for cid, base in [("U1", 8.0), ("U2", 14.0), ("U3", 20.0), ("U4", 11.0)]:
        vals = np.maximum(0.1, rng.normal(base, 1.0, size=len(dates)))
        if cid == "U1":
            vals[22] = 0.2
        frames.append(
            pd.DataFrame(
                {
                    "consumer_id": cid,
                    "timestamp": dates,
                    "consumption_kwh": vals,
                }
            )
        )
    valid_df = pd.concat(frames, ignore_index=True)

    bundle = process_uploaded_csv(valid_df, file_name="test_upload.csv", base_dir=".")
    assert len(bundle.daily_scored) == 120
    assert bundle.consumer_clusters["consumer_id"].nunique() == 4
    assert "risk_priority" in bundle.daily_scored.columns

    # Missing required column raises clean ValueError
    with pytest.raises(ValueError, match="Missing required column"):
        process_uploaded_csv(valid_df[["consumer_id", "timestamp"]], base_dir=".")

    # Non-numeric consumption raises clean ValueError
    bad_vals = valid_df.copy()
    bad_vals["consumption_kwh"] = "bad_value"
    with pytest.raises(ValueError, match="no valid numeric"):
        process_uploaded_csv(bad_vals, base_dir=".")


def test_streamlit_app_renders_all_8_pages_without_exception() -> None:
    at = AppTest.from_file("app.py", default_timeout=30)
    at.run()
    assert not at.exception

    pages = [
        "Overview",
        "Consumption Analytics",
        "Anomaly Detection",
        "Consumer Investigation",
        "Consumer Clustering",
        "Model Performance",
        "Reports",
        "About GridGuard",
    ]
    for page_name in pages:
        at.sidebar.radio[0].set_value(page_name).run(timeout=30)
        assert not at.exception, f"Exception on page {page_name}: {at.exception}"
