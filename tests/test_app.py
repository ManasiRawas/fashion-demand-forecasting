"""Smoke test: the Streamlit app renders every tab without exceptions (needs reports/ from run_pipeline.py)."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not (ROOT / "reports" / "forecast_metrics.json").exists(), reason="run run_pipeline.py first")
def test_app_renders():
    at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=180).run()
    assert not at.exception, at.exception
    assert len(at.tabs) == 6
    assert len(at.metric) >= 12         # planner, recommender and accuracy KPIs
    assert len(at.dataframe) >= 4


@pytest.mark.skipif(not (ROOT / "reports" / "forecast_metrics.json").exists(), reason="run run_pipeline.py first")
def test_style_recommender_and_planner_interact():
    at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=180).run()
    liked = at.multiselect[3]                      # "Items you like"
    liked.select(liked.options[0]).run()
    assert not at.exception
    assert any("Your edit" in m.value for m in at.markdown)
    at.toggle[1].set_value(True).run()             # Black Friday on
    assert not at.exception
