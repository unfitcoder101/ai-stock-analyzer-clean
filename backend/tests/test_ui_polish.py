import pathlib

import pytest
from fastapi.testclient import TestClient

HTML = (pathlib.Path(__file__).resolve().parents[2] / "frontend/index.html").read_text(encoding="utf-8")


@pytest.fixture
def client(offline, loaded_models):
    loaded_models.paper_trades.clear(); loaded_models.open_positions.clear(); loaded_models.position_tracker.clear()
    return TestClient(loaded_models.app)


def test_honest_labels_present():
    assert "EXCELLENT" not in HTML and "sqn_rating" not in HTML
    assert "In-sample rule statistics, enter-every-bar (overlapping trades), no costs. Not evidence of an edge." in HTML
    assert "Single symbol, 70/30 split, no costs, not evidence of an edge" in HTML
    assert "Stock trend:" in HTML and "Regime:" not in HTML
    assert "Model evidence: no demonstrated edge over a plain volatility rule. See Model Evaluation." in HTML
    assert "Model-level evidence, same for every stock." in HTML


def test_evidence_card_lives_in_model_evaluation_not_on_stock_page():
    assert 'id="evidenceCard"' not in HTML.split("async function evidenceHtml")[0]
    assert "await evidenceHtml()" in HTML


def test_cold_start_banner_only_after_3s_and_hidden_on_settle():
    assert "coldStartMs = 3000" in HTML and "if (coldShown) banner(null)" in HTML


def test_dark_chart_shipped():
    assert (pathlib.Path(__file__).resolve().parents[2] / "frontend/reliability_dark.png").exists()
    assert "reliability_dark.png" in HTML


def test_trade_plan_explains_no_entry(client):
    d = client.get("/predict", params={"symbol": "AAPL"}).json()
    tp = d["trade_plan"]
    if d["prediction"] == "HOLD":
        assert isinstance(tp["no_entry_reason"], str) and tp["no_entry_reason"]
    else:
        assert tp["no_entry_reason"] is None


def test_score_note_mentions_calibrated_chance(client):
    d = client.get("/predict", params={"symbol": "AAPL"}).json()
    note = d["score_definitions"]["ml_score"]
    assert "calibrated chance is shown separately" in note and "Neither is a probability of profit" in note
