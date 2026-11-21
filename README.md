# Synthetic Oracle — AI Stock Market Analyzer (research project)

> **Educational use only. Not investment advice.** The machine-learning ensemble in this project
> showed **no demonstrated edge over a simple volatility baseline** in walk-forward testing. All
> scores are heuristic ranking scores, not probabilities.

Synthetic Oracle analyses a US or Indian (NSE) stock and produces:
- a rule-engine verdict (BUY / HOLD / SELL) for paper trading;
- five ML model scores with SHAP explanations;
- trade-plan levels, fundamentals and market context;
- an optional LLM narrative.

The project's main contribution is an honestly evaluated, leakage-checked pipeline, not a trading
strategy.

## Features
- **Search** for US and NSE symbols (built-in list plus live Yahoo search) with a TradingView chart.
- **Analysis (`GET /predict`)**:
  - 22 causal technical features and a 5-model ensemble (DT, RF, LR, XGBoost, Gradient Boosting);
  - SHAP contributions;
  - about 120 rule signals drawn from trading literature (Minervini, Weinstein, Elder, O'Neil,
    Darvas, Livermore, Davey);
  - a composite score with plain-language definitions.
- **Data-quality reporting:** a failed or missing source (VIX, fundamentals, index regime, NSE
  flows, sentiment, SHAP …) is listed as unavailable and gets no credit. It is never replaced with
  a fake value.
- **Paper trading** through an explicit `POST /paper-trades/track` (GET requests are read-only).
- **Model evaluation** view backed by the stored walk-forward results.
- **Watchlist** persisted in the browser, plus a rule-based pre-scan of about 300 symbols.

## Architecture
Static HTML frontend (Netlify) → FastAPI backend (Render) → yfinance / NSE / Groq. See
[`ARCHITECTURE.md`](ARCHITECTURE.md) for the diagram and request flow.

**Tech stack:** Python 3.14.7, FastAPI 0.141, scikit-learn 1.9.1, XGBoost 3.4.1, SHAP 0.54.1,
pandas 3.0, yfinance 1.7, Groq SDK 1.7; vanilla JS with Tailwind CDN and TradingView widget;
pytest.

## New in this version
- **Calibrated probability.** `/predict` now returns `calibrated_probability`: the chance of finishing in the top 30% of the universe over 10 trading days (random = 30%). It comes from an isotonic calibrator fitted on 2019-2024 walk-forward scores and tested on 2025-2026. The gain is small (Brier 0.2100 vs 0.2123 for a constant forecast). It is not a profit forecast. Report: `research/calibration/calibration_report.md`.
- **Checked AI explainer.** The LLM sees only a dict of computed facts, and its text is shown only if every number matches those facts and no advice phrase appears. Otherwise a fixed template is shown. Fields: `explanation`, `explanation_source`, `verification`. It checks numbers and phrases, not meaning. Eval: `research/calibration/explainer_eval.md`.
- **Evidence card.** `GET /evidence` (read-only) returns the headline results, each with its source file. Honest reading: over 8 yearly tests the model ranked no better than a simple volatility rule.
- **Demo.** Start the backend and frontend as below, open http://127.0.0.1:5500 and follow `docs/DEMO_SCRIPT.md`. To regenerate the calibration chart, `python3 -m pip install -r requirements-dev.txt` then `python3 research/calibration/fit_calibration.py`.

## Run locally
```bash
cd ~/dev/ai-stock-analyzer-clean
python3 --version                                # 3.14.x (≥ 3.12 is required by the pins)
python3 -m pip install -r backend/requirements.txt pytest httpx
# only if you use the local Google Sheets journal (backend/sheets_sync.py):
# python3 -m pip install -r backend/requirements-sheets.txt

# backend (terminal 1). Never retrains, never writes model files.
cd ~/dev/ai-stock-analyzer-clean/backend && python3 -m uvicorn main:app --host 127.0.0.1 --port 8000
# frontend (terminal 2) — on localhost it automatically calls http://127.0.0.1:8000
cd ~/dev/ai-stock-analyzer-clean/frontend && python3 -m http.server 5500 --bind 127.0.0.1
# then open http://127.0.0.1:5500/  (not the HTML file directly: the browser would block API calls)
```
Stop either server with `Ctrl+C`. Health check: `curl -s http://127.0.0.1:8000/health` →
`"status":"ok"`, `"features":22`. A step-by-step version with troubleshooting is in
[`DEMO_GUIDE.md`](DEMO_GUIDE.md).

**Optional Google Sheets journal** (`backend/sheets_sync.py`, local only, never on the server):
install `backend/requirements-sheets.txt`, then set `GOOGLE_APPLICATION_CREDENTIALS` to a
service-account JSON stored **outside** the repository (the script refuses in-repo paths). The old
key must be revoked first — see [`MANUAL_SECURITY_ACTIONS.md`](MANUAL_SECURITY_ACTIONS.md).

**Research-only code** (not used by the running app): `backend/train.py`, `backend/walk_forward.py`,
`backend/validation.py`, `backend/shap_analysis.py` (legacy, disabled), `backend/diagnose.py`, and
everything in `research/`. They write only to new directories and refuse to overwrite results.

Optional environment variables (see [`.env.example`](.env.example)): `GROQ_API_KEY`, `GROQ_MODEL`,
`ALLOWED_ORIGINS`, `MODEL_DIR`, `SENTIMENT_URL`. Without `GROQ_API_KEY`, the API returns a clearly
labelled non-LLM explanation.

## Tests
```bash
cd backend && python3 -m pytest tests -q -p no:cacheprovider
```
The suite of 248 tests (last run 2026-11-09: 248 passed) runs offline with mocked Yahoo, NSE,
Groq and sentiment. It covers:
- model-bundle validation (missing, corrupt, wrong-order or wrong-version artifacts), with no
  retraining and no artifact writes;
- feature parity and no look-ahead;
- data-provider failure classification, using the real yfinance exception classes (a rate limit is
  a 503, never a fake "invalid symbol"), single-flight fetching and bounded caches;
- the data-quality policy and read-only GET behaviour;
- POST tracking for both BUY and SELL, with no state change on any rejected or failed request;
- the IST trading-window rule (session boundaries, midnight crossing, weekends, time zones);
- legacy routes (no fabricated numbers), rate-limit identity (no `X-Forwarded-For` spoofing),
  bounded limiter memory, CORS, CSP consistency and secret leakage;
- `build.sh` behaviour and the dependency pins;
- the frontend → backend route map.

A session guard fails the run if any of the 8 model files changes.

## API overview
| Route | Purpose |
|---|---|
| `GET /health` | Model bundle status (503 if invalid) |
| `GET /search?query=` | Symbol search |
| `GET /predict?symbol=` | Full read-only analysis |
| `POST /paper-trades/track?symbol=` | Record a paper trade if the verdict is BUY or SELL |
| `GET /model-stats` | Stored walk-forward evaluation |
| `GET /morning-scan` | Rule-based pre-filter over about 300 symbols |

Full reference: [`API_DOCUMENTATION.md`](API_DOCUMENTATION.md).

## ML pipeline in one paragraph
**Target:** whether a stock's 10-trading-day forward return ranks in the top 30% of the 147-stock
universe on that date. This relative target cancels the market's common move. The return is
computed within each symbol, so labels never cross symbols.

**Features:** 22 causal indicators (`backend/features.py`), the same code for training and serving.

**Training:** chronological split, scaler fit on training rows only, 14-day purge, class-balanced
models.

**Evaluation:** yearly walk-forward with retraining (2019–2026) against volatility, momentum,
trend and random baselines, using non-overlapping periods and block-bootstrap confidence intervals.

## Results (honest summary)
| | Ensemble | Volatility baseline |
|---|---|---|
| Mean walk-forward AUC (8 folds) | 0.555 | **0.567** |
| Folds won | 1/8 | 7/8 |
| Excess return vs baseline per 10 days, 95% CI | −0.12% [−0.27%, +0.04%] | – |
| Calibrated? | No (Brier 0.248 vs 0.212 for a base-rate guess) | – |

The models rank better than chance, but ranking on volatility alone does at least as well.
Details, limitations (survivorship bias, one bull-market period, multiple comparisons) and future
work are in [`RESEARCH_REPORT.md`](RESEARCH_REPORT.md) and [`MODEL_CARD.md`](MODEL_CARD.md).
To reproduce the numbers, run `RESEARCH_OUT=research/experiments/<new_name> python3 research/research_eval.py`
(about 21 minutes; needs `backend/data_cache.pkl`). Every research script writes only to a new
directory and refuses to overwrite earlier results or the served models.

**New (2026-11-09): volatility-confound experiment.** The original label rewards volatile stocks
(40.5% of "winners" are in the most volatile third). With a volatility-adjusted, market-separated
label the ensemble's mean yearly AUC is 0.516 vs 0.518 for a simple low-volatility rule, and its rank
correlation is 0.002 (t 0.27). No detectable edge either way: an honest negative result. See [`EXPERIMENT_RESULTS.md`](EXPERIMENT_RESULTS.md),
[`RESEARCH_METHODOLOGY.md`](RESEARCH_METHODOLOGY.md), [`KNOWN_LIMITATIONS.md`](KNOWN_LIMITATIONS.md),
[`PROJECT_ARCHITECTURE.md`](PROJECT_ARCHITECTURE.md) and the step-by-step [`DEMO_GUIDE.md`](DEMO_GUIDE.md).

## Deployment
Render (backend, Python 3.14.7, `bash build.sh`, `uvicorn main:app --host 0.0.0.0 --port $PORT`) and
Netlify (static `frontend/`). These have **not** been deployed or verified from this repository; see
[`DEPLOYMENT.md`](DEPLOYMENT.md). Security notes and the **required Google key rotation** are in
[`SECURITY.md`](SECURITY.md).

## Disclaimer
Market data comes from Yahoo Finance through the unofficial yfinance library, which is "not
affiliated, endorsed, or vetted by Yahoo" and intended for research and educational use. Data can
be delayed, missing or wrong. Nothing here is a recommendation to buy or sell any security.
