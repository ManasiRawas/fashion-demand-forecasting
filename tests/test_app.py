"""Smoke test: the Streamlit app renders every tab without exceptions (needs reports/ from run_pipeline.py)."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not (ROOT / "reports" / "forecast_metrics.json").exists(), reason="run run_pipeline.py first")
def test_app_renders():
    at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=180).run()
    assert not at.exception, at.exception
    assert len(at.tabs) == 4
    assert len(at.metric) >= 8          # 4 forecast KPIs + 4 recommender KPIs
    assert len(at.dataframe) >= 4       # accuracy table, purchases, recommendations, segments
