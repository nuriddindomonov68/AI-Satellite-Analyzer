"""Smoke test: the Streamlit app starts without exceptions on every page."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit.testing.v1")
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def test_app_starts_and_renders():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception


def test_diagnostics_page_renders():
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.sidebar.radio[0].set_value("Diagnostics").run()
    assert not at.exception


def test_sample_workflow_runs_end_to_end():
    """Synthetic sample -> run analysis (detection off: no model/internet needed)."""
    at = AppTest.from_file(APP, default_timeout=90).run()
    [b for b in at.button if "synthetic sample" in b.label][0].click().run()
    at.sidebar.checkbox[0].uncheck().run()
    [b for b in at.button if "Run analysis" in b.label][0].click().run()
    assert not at.exception, at.exception
    assert not at.error
    assert any("Objects detected" in m.label for m in at.metric)
