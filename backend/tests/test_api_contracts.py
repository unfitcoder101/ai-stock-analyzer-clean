"""API behaviour: data-quality policy, tracking semantics, legacy routes, failures, secrets."""
import os
from datetime import datetime

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import data
from conftest import FakeYF, FakeTicker, make_ohlcv


@pytest.fixture
def client(offline, loaded_models):
    loaded_models.paper_trades.clear(); loaded_models.open_positions.clear(); loaded_models.position_tracker.clear()
    return TestClient(loaded_models.app)


# ── data-quality policy ───────────────────────────────────────────────────
def test_missing_context_is_reported_not_invented(client, offline):
    offline.empty |= {"^VIX", "^GSPC", "^TNX", "XLK"}
    d = client.get("/predict", params={"symbol": "AAPL"}).json()
    dq = set(d["data_quality"]["unavailable"])
    assert {"vix", "index_regime", "interest_rates", "relative_strength", "sector", "fundamentals"} <= dq
    ds = d["davey_signals"]
    assert ds["vix"] is None and ds["vix_zone"] == "UNAVAILABLE"
    assert ds["mkt_stage2"] is False and ds["mkt_stage4"] is False and ds["mkt_return"] is None
    assert ds["sector_uptrend"] is False
    ld = ds["lynch_data"]
    assert ld["debt_to_equity"] is None and ld["debt_zone"] == "UNKNOWN"
    assert ld["profit_margin"] is None and ld["lynch_category"] == "UNKNOWN" and ld["peg_zone"] == "UNKNOWN"
    joined = " ".join(d["signals"])
    for fabricated in ("VIX", "Safe Balance Sheet", "Index Stage 2", "RS Neutral", "Cash Flow"):
        assert fabricated not in joined


def test_real_fundamentals_flow_through(client, monkeypatch):
    class Rich(FakeTicker):
        def __init__(self, s):
            super().__init__(s)
            self.info = {"longName": "Acme Corp", "debtToEquity": 45.0, "profitMargins": 0.25, "revenueGrowth": 0.12}
    import main
    monkeypatch.setattr(data.yf, "Ticker", Rich, raising=False)
    d = client.get("/predict", params={"symbol": "AAPL"}).json()
    ld = d["davey_signals"]["lynch_data"]
    assert d["company"] == "Acme Corp"
    assert ld["debt_to_equity"] == 0.45 and ld["debt_zone"] == "SAFE"
    assert ld["profit_margin"] == 25.0 and ld["lynch_category"] == "STALWART"


def test_freshness_and_definitions_present(client):
    d = client.get("/predict", params={"symbol": "TCS.NS"}).json()
    assert d["data_quality"]["price_data"]["last_bar"]
    assert "NOT a probability" in d["score_definitions"]["confidence"]
    assert set(d["models"].values()) <= {"TOP30", "NOT_TOP30"}
    assert "Not investment advice" in d["disclaimer"]
    assert {"nse_pcr", "nse_delivery", "nse_fii_dii"} <= set(d["data_quality"]["unavailable"])


# ── input validation & status codes ───────────────────────────────────────
@pytest.mark.parametrize("bad", ["", "   ", "AAPL;DROP", "../etc", "A" * 30, "<script>"])
def test_invalid_symbol_format_422(client, bad):
    r = client.get("/predict", params={"symbol": bad})
    assert r.status_code == 422


def test_lowercase_symbol_normalised(client):
    r = client.get("/predict", params={"symbol": " aapl "})
    assert r.status_code == 200 and r.json()["symbol"] == "AAPL"


def test_provider_outage_is_503(client, monkeypatch):
    def boom(*a, **k):
        raise data.DataUnavailable(503, "Market data provider unavailable; try again shortly")
    import main
    monkeypatch.setattr(main, "fetch_history", boom)
    r = client.get("/predict", params={"symbol": "AAPL"})
    assert r.status_code == 503 and "unavailable" in r.json()["error"]


def test_insufficient_history_is_422(client, monkeypatch):
    import main
    monkeypatch.setattr(main, "fetch_history", lambda s: make_ohlcv(150))
    assert client.get("/predict", params={"symbol": "AAPL"}).status_code == 422


@pytest.mark.parametrize("q", ["", "a" * 41, "<img>"])
def test_search_validation(client, q):
    assert client.get("/search", params={"query": q}).status_code == 422


def test_search_merges_yahoo_and_survives_failure(client, offline):
    offline.Search = None   # attribute access fails inside _yahoo_search -> builtin list only
    r = client.get("/search", params={"query": "tcs"})
    assert r.status_code == 200 and r.json()[0]["symbol"] == "TCS.NS"


# ── tracking semantics ────────────────────────────────────────────────────
def test_get_never_mutates_even_with_track_true(client, loaded_models):
    m = loaded_models
    for _ in range(3):
        r = client.get("/predict", params={"symbol": "AAPL", "track": "true"})
        assert r.status_code == 200 and r.json()["tracked"] is False
    assert m.paper_trades == [] and m.position_tracker == {} and m.open_positions == []


def test_post_track_records_only_buy_or_sell(client, offline, loaded_models, monkeypatch):
    """Deterministic HOLD (seed 27 outside the US window) must record nothing; the same data
    inside the window is a BUY and must record exactly one trade."""
    import main
    offline.seeds["AAPL"] = 27; offline.drift["AAPL"] = 0.004
    monkeypatch.setattr(main, "_now_ist", lambda: datetime(2026, 11, 3, 9, 0, tzinfo=main.IST))
    hold = client.post("/paper-trades/track", params={"symbol": "AAPL"}).json()
    assert hold["analysis"]["tracked"] is True and hold["prediction"] == "HOLD"
    assert hold["recorded"] is False and hold["trade"] is None
    assert loaded_models.paper_trades == [] and loaded_models.open_positions == []
    assert loaded_models.position_tracker == {}
    monkeypatch.setattr(main, "_now_ist", lambda: datetime(2026, 11, 3, 21, 0, tzinfo=main.IST))
    buy = client.post("/paper-trades/track", params={"symbol": "AAPL"}).json()
    assert buy["prediction"] == "BUY" and buy["recorded"] is True
    assert len(loaded_models.paper_trades) == 1 and loaded_models.paper_trades[0]["prediction"] == "BUY"


def test_cross_origin_post_preflight_rejected(client):
    r = client.options("/paper-trades/track", headers={"Origin": "https://evil.example",
                                                       "Access-Control-Request-Method": "POST"})
    assert r.headers.get("access-control-allow-origin") is None


# ── legacy routes ─────────────────────────────────────────────────────────
@pytest.mark.parametrize("route", ["/simulate-profit", "/portfolio-backtest"])
def test_retired_routes_410(client, route):
    r = client.get(route)
    assert r.status_code == 410 and "retired" in r.json()["error"]


def test_model_stats_reports_stored_walk_forward(client):
    r = client.get("/model-stats")
    assert r.status_code == 200
    d = r.json()
    wf = pd.read_csv(os.path.join(os.path.dirname(os.path.dirname(__file__)), "walk_forward_results.csv"))
    assert d["summary"]["years_tested"] == len(wf)
    assert d["summary"]["mean_auc_ensemble"] == round(float(wf.auc_ensemble.mean()), 4)
    assert d["summary"]["years_ensemble_beats_baseline_excess_return"] == int((wf.ens_minus_ATR > 0).sum())
    assert "No demonstrated edge" in d["conclusion"]


def test_backtest_labels_itself_honestly(client):
    r = client.get("/backtest", params={"symbol": "AAPL"})
    assert r.status_code == 200 and "NOT the served 22-feature ensemble" in r.json()["method"]


def test_backtest_invalid_symbol(client):
    assert client.get("/backtest", params={"symbol": "ZZZZINVALID"}).status_code == 404
    assert client.get("/backtest", params={"symbol": "<bad>"}).status_code == 422


def test_expectancy_and_should_trade_respond(client):
    assert client.get("/expectancy", params={"symbol": "AAPL"}).status_code == 200
    assert client.get("/should-trade", params={"symbol": "AAPL"}).status_code == 200


# ── AI / SHAP failure handling ────────────────────────────────────────────
def test_groq_failure_is_labelled_and_key_never_leaks(client, monkeypatch):
    import main, ai, groq
    secret = "gsk_TEST_ONLY_not_a_real_key_1234567890"
    monkeypatch.setenv("GROQ_API_KEY", secret)

    class Exploding:
        def __init__(self, **kw):
            raise RuntimeError(f"auth failed for key {kw.get('api_key')}")
    monkeypatch.setattr(groq, "Groq", Exploding)
    monkeypatch.setattr(main, "analyze_stock_ai", ai.analyze_stock_ai)
    r = client.get("/predict", params={"symbol": "AAPL"})
    assert r.status_code == 200
    d = r.json()
    assert d["ai_available"] is False and "not by an LLM" in d["ai_analysis"]
    assert secret not in r.text


def test_shap_failure_is_explicit(client, loaded_models, monkeypatch):
    class Broken:
        def shap_values(self, X):
            raise RuntimeError("boom")
    monkeypatch.setattr(loaded_models, "explainer", Broken())
    d = client.get("/predict", params={"symbol": "AAPL"}).json()
    assert d["explainability"] is None and d["shap_available"] is False and "shap" in d["data_quality"]["unavailable"]


def test_no_secret_values_in_health_or_errors(client, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_TEST_ONLY_not_a_real_key_1234567890")
    for r in (client.get("/health"), client.get("/predict", params={"symbol": "<x>"}), client.get("/simulate-profit")):
        assert "gsk_" not in r.text and "PRIVATE KEY" not in r.text


# ── trading-window clock is IST regardless of server timezone ─────────────
def test_trading_window_uses_ist(client, offline, loaded_models, monkeypatch):
    """Same data (AAPL seed 27 = a BUY setup); only the IST clock changes. 21:00 IST is inside
    the US window (20:00-01:00 IST) and 09:00 IST is outside, so the window alone flips BUY->HOLD."""
    import main
    offline.seeds["AAPL"] = 27; offline.drift["AAPL"] = 0.004
    monkeypatch.setattr(main, "_now_ist", lambda: datetime(2026, 11, 3, 21, 0, tzinfo=main.IST))
    inside = client.get("/predict", params={"symbol": "AAPL"}).json()
    monkeypatch.setattr(main, "_now_ist", lambda: datetime(2026, 11, 3, 9, 0, tzinfo=main.IST))
    outside = client.get("/predict", params={"symbol": "AAPL"}).json()
    assert inside["prediction"] == "BUY"
    assert outside["prediction"] == "HOLD"
    assert any("Outside optimal US trading window" in x for x in outside["signals"])
    assert not any("Outside optimal US trading window" in x for x in inside["signals"])


# ── deterministic BUY / SELL scenarios (seeds found by searching the synthetic generator) ──
@pytest.fixture
def us_session(monkeypatch, loaded_models):
    import main
    monkeypatch.setattr(main, "_now_ist", lambda: datetime(2026, 11, 3, 21, 0, tzinfo=main.IST))  # inside US window


@pytest.mark.parametrize("seed,verdict", [(27, "BUY"), (8, "SELL")])
def test_get_shows_verdict_without_recording(client, offline, us_session, loaded_models, seed, verdict):
    offline.seeds["AAPL"] = seed; offline.drift["AAPL"] = 0.004
    d = client.get("/predict", params={"symbol": "AAPL"}).json()
    assert d["prediction"] == verdict
    tp = d["trade_plan"]
    if verdict == "BUY":
        assert tp["stop_loss"] < tp["entry"] < tp["target"]
    else:                                    # regression: SELL used to crash (top_loss typo)
        assert tp["target"] < tp["entry"] < tp["stop_loss"]
    assert loaded_models.paper_trades == [] and loaded_models.position_tracker == {}


@pytest.mark.parametrize("seed,verdict", [(27, "BUY"), (8, "SELL")])
def test_post_records_paper_trade(client, offline, us_session, loaded_models, seed, verdict):
    offline.seeds["AAPL"] = seed; offline.drift["AAPL"] = 0.004
    body = client.post("/paper-trades/track", params={"symbol": "AAPL"}).json()
    assert body["prediction"] == verdict and body["recorded"] is True
    assert body["trade"]["symbol"] == "AAPL" and len(loaded_models.paper_trades) == 1
    assert loaded_models.position_tracker["AAPL"]["direction"] == verdict
    assert client.get("/paper-trades").json()["total_trades"] == 1


# ── abuse protection ──────────────────────────────────────────────────────
def test_rate_limit_returns_429_with_cors_headers(client, loaded_models, monkeypatch):
    monkeypatch.setitem(loaded_models._RATE_LIMITS, "/search", (3, 60))
    h = {"Origin": "https://stock-advisor-here.netlify.app"}
    codes = [client.get("/search", params={"query": "tcs"}, headers=h).status_code for _ in range(4)]
    assert codes == [200, 200, 200, 429]
    r = client.get("/search", params={"query": "tcs"}, headers=h)
    assert r.headers.get("retry-after") == "60"
    assert r.headers.get("access-control-allow-origin") == h["Origin"]   # browser can read the 429


def test_concurrent_scan_refused(client, loaded_models):
    assert loaded_models._scan_lock.acquire(blocking=False)
    try:
        for route in ("/scan", "/top-opportunity", "/morning-scan"):
            r = client.get(route)
            assert r.status_code == 429 and "already running" in r.json()["error"]
    finally:
        loaded_models._scan_lock.release()


def test_morning_scan_small_universe(client, loaded_models, monkeypatch):
    """Exercise the real /morning-scan code path on the mocked provider (no live Yahoo)."""
    r = client.get("/morning-scan")
    assert r.status_code == 200
    d = r.json()
    assert d["scanned"] > 0 and isinstance(d["candidates"], list) and "pre-filtered" in d["note"]


def test_sentiment_fallback_parses_nested_news(client, monkeypatch):
    class Newsy(FakeTicker):
        def __init__(self, s):
            super().__init__(s)
            self.news = [{"content": {"title": "Shares surge on record profit", "summary": "strong growth"}}]
    import main
    monkeypatch.setattr(main.yf, "Ticker", Newsy, raising=False)
    d = client.get("/predict", params={"symbol": "AAPL"}).json()
    assert d["sentiment"]["score_raw"] == 1.0 and d["data_quality"]["sentiment_available"] is True


def test_sentiment_without_news_is_unavailable_not_zero(client):
    d = client.get("/predict", params={"symbol": "AAPL"}).json()     # FakeTicker.news == []
    assert d["data_quality"]["sentiment_available"] is False and "sentiment" in d["data_quality"]["unavailable"]


# ── POST /paper-trades/track: rejected requests must not change state ─────
def _state(m):
    import copy
    return (copy.deepcopy(m.paper_trades), copy.deepcopy(m.open_positions), copy.deepcopy(m.position_tracker))


@pytest.mark.parametrize("params,status", [
    ({}, 422),                                   # missing symbol
    ({"symbol": ""}, 422),
    ({"symbol": "AA PL"}, 422),
    ({"symbol": "<script>"}, 422),
    ({"symbol": "A" * 200}, 422),
    ({"symbol": "ZZZZINVALID"}, 404),            # well-formed but unknown to the provider
])
def test_post_track_rejects_bad_input_without_mutation(client, us_session, loaded_models, params, status):
    before = _state(loaded_models)
    r = client.post("/paper-trades/track", params=params)
    assert r.status_code == status
    assert "Traceback" not in r.text
    assert _state(loaded_models) == before


def test_post_track_ignores_client_supplied_action(client, offline, loaded_models, monkeypatch):
    """The verdict comes from the analysis only: a client cannot force a BUY on a HOLD."""
    import main
    offline.seeds["AAPL"] = 27; offline.drift["AAPL"] = 0.004
    monkeypatch.setattr(main, "_now_ist", lambda: datetime(2026, 11, 3, 9, 0, tzinfo=main.IST))  # -> HOLD
    r = client.post("/paper-trades/track", params={"symbol": "AAPL", "action": "BUY", "prediction": "BUY"})
    assert r.status_code == 200 and r.json()["prediction"] == "HOLD" and r.json()["recorded"] is False
    assert loaded_models.paper_trades == [] and loaded_models.open_positions == []


def test_post_track_with_json_body_does_not_crash_or_mutate(client, us_session, loaded_models):
    before = _state(loaded_models)
    r = client.post("/paper-trades/track", content=b"{not json", headers={"Content-Type": "application/json"})
    assert r.status_code == 422 and _state(loaded_models) == before


def test_get_on_track_route_is_not_allowed(client, loaded_models):
    r = client.get("/paper-trades/track", params={"symbol": "AAPL"})
    assert r.status_code == 405 and loaded_models.paper_trades == []


def test_post_track_failure_mid_analysis_rolls_back(client, offline, us_session, loaded_models, monkeypatch):
    """_analyze writes position_tracker before it appends the trade; an error in between
    must not leave a half-recorded position."""
    import main
    offline.seeds["AAPL"] = 27; offline.drift["AAPL"] = 0.004            # BUY setup
    real_append = main.paper_trades.append

    def boom(_trade):
        raise RuntimeError("simulated failure after position_tracker was written")
    monkeypatch.setattr(main, "paper_trades", type("L", (list,), {"append": lambda self, t: boom(t)})())
    with pytest.raises(RuntimeError):
        TestClient(main.app, raise_server_exceptions=True).post("/paper-trades/track", params={"symbol": "AAPL"})
    assert main.position_tracker == {} and main.open_positions == [] and list(main.paper_trades) == []


def test_post_track_model_unavailable_is_503_without_mutation(client, loaded_models, monkeypatch):
    monkeypatch.setitem(loaded_models.MODEL_STATE, "ok", False)
    before = _state(loaded_models)
    r = client.post("/paper-trades/track", params={"symbol": "AAPL"})
    assert r.status_code == 503 and _state(loaded_models) == before


def test_post_track_provider_outage_is_503_without_mutation(client, loaded_models, monkeypatch):
    def boom(*a, **k):
        raise data.DataUnavailable(503, "Market data provider unavailable; try again shortly")
    monkeypatch.setattr(loaded_models, "fetch_history", boom)
    before = _state(loaded_models)
    r = client.post("/paper-trades/track", params={"symbol": "AAPL"})
    assert r.status_code == 503 and _state(loaded_models) == before


def test_every_feature_read_by_analyze_is_produced():
    """Each latest.get("col", default) in _analyze reads a column prepare_features() always
    creates, so the fallback defaults are dead and cannot inject optimistic values."""
    import inspect, re, main
    body = inspect.getsource(main._analyze)
    keys = set(re.findall(r'latest\.get\("([^"]+)"', body))
    assert len(keys) > 50
    cols = set(main.prepare_features(make_ohlcv(600)).columns)
    assert keys - cols == set()
    assert not re.search(r'latest\.get\("[^"]+",\s*True\)', body)       # no optimistic boolean fallbacks


# ── /model-stats: never a partial or invented summary ────────────────────
def test_model_stats_matches_known_evaluation(client):
    s = client.get("/model-stats").json()["summary"]
    assert s["years_tested"] == 8
    assert s["mean_auc_ensemble"] < s["mean_auc_volatility_baseline"]       # 0.5574 < 0.5667
    assert s["years_ensemble_auc_above_baseline"] == 1


@pytest.mark.parametrize("content", [
    None,                                                     # file missing
    "",                                                       # empty file
    "year,auc_ensemble\n2019,0.55\n",                         # required columns missing
    "year,auc_ensemble,auc_ATR_baseline,ens_minus_ATR\n",     # header only
    "year,auc_ensemble,auc_ATR_baseline,ens_minus_ATR\n2019,,0.57,0.0\n",   # NaN value
])
def test_model_stats_unavailable_is_503_not_fake(client, loaded_models, monkeypatch, tmp_path, content):
    path = tmp_path / "wf.csv"
    if content is not None:
        path.write_text(content)
    monkeypatch.setattr(loaded_models, "WALK_FORWARD_RESULTS", str(path))
    r = client.get("/model-stats")
    assert r.status_code == 503 and r.json() == {"error": "walk-forward results not available"}
    assert str(tmp_path) not in r.text                        # no filesystem paths leak


@pytest.mark.parametrize("route", ["/simulate-profit", "/portfolio-backtest"])
def test_retired_routes_return_no_numbers(client, route):
    body = client.get(route, params={"symbol": "AAPL", "mode": "simple"}).json()
    assert set(body) == {"error"}                             # no capital / return figures at all


def test_yahoo_search_cache_is_bounded(loaded_models, monkeypatch):
    m = loaded_models
    monkeypatch.setattr(m, "_yahoo_search_cache", {})
    monkeypatch.setattr(m, "_YAHOO_SEARCH_CACHE_MAX", 20)
    monkeypatch.setattr(m.yf, "Search", lambda q, **k: type("S", (), {"quotes": []})(), raising=False)
    for i in range(200):
        m._yahoo_search(f"query {i}")
    assert len(m._yahoo_search_cache) == 20 and "query 199" in m._yahoo_search_cache


class _LockCheckedDict(dict):
    """Records any cache access made while the search lock is NOT held."""
    def __init__(self, lock):
        super().__init__(); self.lock = lock; self.unlocked = []

    def _chk(self, op):
        if not self.lock.locked():
            self.unlocked.append(op)

    def get(self, *a):
        self._chk("get"); return super().get(*a)

    def pop(self, *a):
        self._chk("pop"); return super().pop(*a)

    def __setitem__(self, k, v):
        self._chk("set"); super().__setitem__(k, v)

    def __delitem__(self, k):
        self._chk("del"); super().__delitem__(k)

    def __iter__(self):
        self._chk("iter"); return super().__iter__()

    def __len__(self):
        self._chk("len"); return super().__len__()


def _stub_search(monkeypatch, m, delay=0.0):
    import time as _t

    class S:
        def __init__(self, q, **k):
            _t.sleep(delay)
            self.quotes = [{"symbol": q.upper().replace(" ", "")[:10], "shortname": q, "quoteType": "EQUITY"}]
    monkeypatch.setattr(m.yf, "Search", S, raising=False)


def test_yahoo_search_cache_every_access_holds_the_lock(loaded_models, monkeypatch):
    """Single-threaded, so the check is deterministic: any access outside the lock is recorded."""
    m = loaded_models
    cache = _LockCheckedDict(m._yahoo_search_lock)
    monkeypatch.setattr(m, "_yahoo_search_cache", cache)
    monkeypatch.setattr(m, "_YAHOO_SEARCH_CACHE_MAX", 5)
    _stub_search(monkeypatch, m)
    for i in range(30):
        m._yahoo_search(f"q{i % 12}")          # misses, hits and evictions
    assert cache.unlocked == [] and len(dict.keys(cache)) <= 5


def test_yahoo_search_cache_concurrent_search_and_eviction(loaded_models, monkeypatch):
    import threading
    m = loaded_models
    cache = _LockCheckedDict(m._yahoo_search_lock)
    monkeypatch.setattr(m, "_yahoo_search_cache", cache)
    monkeypatch.setattr(m, "_YAHOO_SEARCH_CACHE_MAX", 8)
    _stub_search(monkeypatch, m, delay=0.001)
    errors, results, sizes = [], [], []
    start = threading.Barrier(16)

    def worker(n):
        try:
            start.wait()
            for i in range(60):
                q = f"q{(n * 7 + i) % 40}"         # 40 distinct keys >> max 8: constant eviction
                out = m._yahoo_search(q)
                results.append((q, out))
                with m._yahoo_search_lock:
                    sizes.append(dict.__len__(cache))
        except Exception as e:                       # e.g. KeyError / RuntimeError from a racing evict
            errors.append(repr(e))

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert errors == []
    assert len(results) == 16 * 60 and max(sizes) <= 8
    for q, out in results:                           # response format preserved, never mixed up
        assert out == [{"symbol": q.upper(), "name": q, "exchange": None, "source": "yahoo"}]
    assert not [op for op in cache.unlocked if op != "get"] and cache.unlocked == []


# ── honest labelling of scores (Part 6) ───────────────────────────────────
def test_ui_never_presents_scores_as_probability_or_accuracy():
    import re
    html = open(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "frontend", "index.html")).read()
    assert "COMPOSITE SCORE" in html and "not a probability" in html.lower()
    assert "kv('Accuracy'" not in html and "Win rate (trades)" in html
    # every mention of probability/confidence in visible text is a negation or the field id
    # the calibrated_probability field id is allowed; its tooltip still has to say "not a profit forecast"
    html_chk = html.replace("calibrated_probability", "calibrated_field")
    for m in re.finditer(r"(?i)probabilit\w*", html_chk):
        ctx = html_chk[max(0, m.start() - 40):m.start()].lower()
        assert "not" in ctx or "no " in ctx, html_chk[m.start() - 60:m.end() + 20]
    assert not re.search(r"(?i)>\s*confidence\s*<", html)                 # no visible "Confidence" label


def test_score_definitions_say_heuristic_not_probability(client):
    d = client.get("/predict", params={"symbol": "AAPL"}).json()["score_definitions"]
    assert "NOT a probability" in d["confidence"] and "Uncalibrated" in d["ml_score"]


def test_backtest_reports_win_rate_and_no_invented_profit_factor(client):
    d = client.get("/backtest", params={"symbol": "AAPL"}).json()
    assert d["win_rate"] == d["accuracy"]
    assert d["profit_factor"] is None or (isinstance(d["profit_factor"], (int, float)) and d["profit_factor"] != 999)
    assert "not classifier accuracy" in d["honest_note"]


def test_no_profit_factor_sentinels_in_source():
    src = open(os.path.join(os.path.dirname(os.path.dirname(__file__)), "main.py")).read()
    assert "if gross_losses > 0 else 999" not in src and "if total_loss > 0 else 0" not in src
