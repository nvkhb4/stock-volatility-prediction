"""Smoke test: the Streamlit app runs end to end and shows every required section."""
from pathlib import Path

import pytest

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


@pytest.fixture(scope="module")
def app_after_submit():
    at = AppTest.from_file(str(APP), default_timeout=120).run()
    assert not at.exception
    at.get("form_submit_button")[0].click().run()
    return at


def test_app_starts_and_waits_for_input():
    at = AppTest.from_file(str(APP), default_timeout=120).run()
    assert not at.exception
    assert any("Predict and explain" in i.value for i in at.info)
    assert len(at.number_input) == 19                      # one field per model feature


def test_submit_shows_prediction_and_all_diagnostics(app_after_submit):
    at = app_after_submit
    assert not at.exception
    labels = {m.label for m in at.metric}
    assert {"Probability of HIGH volatility", "Probability of NOT high", "Alert cutoff",
            "Local weighted fidelity (R²)", "Top-3 agreement", "Direction agreement"} <= labels
    assert any("Verdict" in e.value for e in list(at.error) + list(at.success))


def test_submit_shows_every_required_section(app_after_submit):
    headings = {h.value for h in app_after_submit.subheader}
    assert {"In plain language", "Why: SHAP and LIME", "Diagnostics",
            "Do SHAP and LIME agree?", "Limitations"} <= headings


def test_app_states_the_scale_and_that_it_is_not_investment_advice(app_after_submit):
    text = " ".join(m.value for m in app_after_submit.markdown)
    assert "probability" in text.lower() and "scale" in text.lower()
    assert "not investment advice" in text.lower() or any(
        "not investment advice" in c.value.lower() for c in app_after_submit.caption)


def test_number_inputs_enforce_the_hard_limits(app_after_submit):
    widgets = {n.label: n for n in app_after_submit.number_input}
    share = widgets["Share of stocks above 50-day average"]
    assert (share.min, share.max) == (0.0, 1.0)
    assert widgets["Volatility, 21 days"].min == 0.0
