import joblib
import numpy as np
import random
import pandas as pd
import requests
import copy
import csv
import os                     
import yfinance as yf
from datetime import datetime, timedelta, time as dtime
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from model_bundle import load_bundle, ModelBundleError
from data import get_stock_data, get_stock_info, download, fetch_history, get_fundamentals, freshness, DataUnavailable
from features import MODEL_FEATURES, latest_model_row
import re
import logging
import threading
from zoneinfo import ZoneInfo
from ai import analyze_stock_ai                  
from explain_check import build_facts, generate_explanation
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier                  
import shap
import warnings
warnings.filterwarnings("ignore")

print("STOCKSIGNAL v3 — DAVEY + O'NEIL + ALDRIDGE EDITION")

dt_model = None; rf_model = None; lr_model = None; xgb_model = None; gb_model = None
scaler = None; explainer = None
FEATURE_COLS_SAVED = None
MODEL_STATE = {"ok": False, "error": "models not loaded yet"}
log = logging.getLogger("oracle")
IST = ZoneInfo("Asia/Kolkata")
_tracking_lock = threading.Lock()
SENTIMENT_URL = os.environ.get("SENTIMENT_URL", "https://stocksignal-sentiment.onrender.com/sentiment")
DISCLAIMER = ("Educational research project. Not investment advice. Model outputs are experimental "
              "signals with no demonstrated edge over a simple volatility baseline.")
try:
    from calibration.apply import calibration_fields as _calibration_fields
except Exception:  # never let calibration break predict
    def _calibration_fields(score):
        return {"calibrated_probability": None, "calibration_note": "Calibrator unavailable; no probability shown."}

SCORE_DEFINITIONS = {
    "prediction": "Rule-engine verdict (BUY/HOLD/SELL) for paper trading; not a forecast of profit.",
    "ml_score": "Mean predict_proba of 5 models that the stock lands in the top 30% of 10-trading-day returns across the training universe, x100. Raw score (Uncalibrated ranking score). The calibrated chance is shown separately. Neither is a probability of profit.",
    "technical_score": "Raw rule-engine sum mapped linearly from [-12, +12] to [0, 100] and clipped.",
    "confidence": "Composite = 0.5*ml_score + 0.3*technical_score + 0.2*sentiment (each 0-100). Heuristic ranking score, NOT a probability. Verdicts below 52 are forced to HOLD.",
    "models": "TOP30 = that model predicts a top-30% relative 10-day return; NOT_TOP30 otherwise. Model errors are correlated, so votes are not independent.",
    "explainability": "SHAP values of the XGBoost model in log-odds units for the 22 inputs.",
    "horizon": "10 trading days, relative to other stocks in the training universe.",
}


def _now_ist():
    return datetime.now(IST)


_NSE_WINDOW = (dtime(10, 30), dtime(15, 0))   # NSE 09:15-15:30 IST minus first 75 / last 30 min
_US_WINDOW = (dtime(20, 0), dtime(1, 0))      # US cash session in IST minus ~first 60 / last 30 min


def in_trading_window(symbol, now):
    """True when `now` falls inside the "optimal" window for the symbol's exchange.

    `now` must be timezone-aware (any zone; it is converted to IST); a naive datetime is
    rejected because its zone would be a guess. Boundaries are inclusive. Weekends have no
    session: the US window opens Mon-Fri at 20:00 IST and runs past midnight, so it is open
    Tue-Sat until 01:00 IST. Known limits: the US window is fixed in IST and does not move
    with US daylight-saving time, and exchange holidays are not modelled."""
    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("in_trading_window needs a timezone-aware datetime")
    local = now.astimezone(IST)
    t, wd = local.time(), local.weekday()          # Mon=0 ... Sun=6
    if ".NS" in symbol:
        return wd < 5 and _NSE_WINDOW[0] <= t <= _NSE_WINDOW[1]
    evening = wd < 5 and t >= _US_WINDOW[0]        # session that opened this (US) weekday
    after_midnight = 1 <= wd <= 5 and t <= _US_WINDOW[1]   # tail of the previous weekday's session
    return evening or after_midnight


def _r(x, n=2):
    return None if x is None else round(float(x), n)


class AnalysisError(Exception):
    def __init__(self, status_code, message):
        super().__init__(message)
        self.status_code = status_code
        self.message = message


_SYMBOL_RE = re.compile(r"^[A-Z0-9^][A-Z0-9.\-=&]{0,19}$")


def normalize_symbol(raw):
    sym = (raw or "").strip().upper()
    if not _SYMBOL_RE.match(sym):
        raise AnalysisError(422, "Invalid symbol format. Examples: AAPL, NVDA, RELIANCE.NS, TCS.NS")
    return sym


def composite_score(ml_score, technical_score, sentiment_norm):
    """Weighted 0.5/0.3/0.2 blend of three 0-100 inputs. A heuristic ranking aid, NOT a probability."""
    return round(0.5 * ml_score + 0.3 * technical_score + 0.2 * sentiment_norm, 2)

model_weights = {"dt": 0.20, "rf": 0.20, "lr": 0.20, "xgb": 0.20, "gb": 0.20}
model_performance = {"dt": [], "rf": [], "lr": [], "xgb": []}
last_trade_time = None
paper_trades = []; paper_balance = 100000; open_positions = []
position_tracker = {}
# Cache fundamentals — prevents yfinance rate limiting                      
_fundamental_cache = {}
_cache_timestamp   = {}
CACHE_TTL          = 3600  # 1 hour

app = FastAPI(title="Synthetic Oracle API", description=DISCLAIMER)


@app.exception_handler(AnalysisError)
def _analysis_error_handler(request, exc):
    return JSONResponse(status_code=exc.status_code, content={"error": exc.message})

# ── Market data cache (computed once per market, reused for 30 min) ──
_market_cache = {}
MARKET_CACHE_TTL = 1800  # 30 minutes

BREADTH_SYMBOLS = {
    "us": ["AAPL","MSFT","GOOGL","NVDA","META","AMZN","TSLA","AMD","JPM","V",
           "UNH","JNJ","WMT","XOM","BAC","GS","HD","MCD","KO","PG"],
    "india": ["RELIANCE.NS","TCS.NS","HDFCBANK.NS","INFY.NS","ICICIBANK.NS",
              "SBIN.NS","WIPRO.NS","HCLTECH.NS","AXISBANK.NS","LT.NS",
              "MARUTI.NS","BAJFINANCE.NS","TITAN.NS","ASIANPAINT.NS","ONGC.NS",
              "NTPC.NS","SUNPHARMA.NS","DRREDDY.NS","CIPLA.NS","TATASTEEL.NS"],
}


def get_cached_market_data(is_india=False):
    """Breadth, index regime/returns and US 10y-rate trend, cached per market.
    A source that fails is listed in result["unavailable"] and stays neutral
    (no bullish or bearish credit) instead of using made-up values."""
    import time
    now = time.time()
    key = "india" if is_india else "us"
    hit = _market_cache.get(key)
    if hit and (now - hit[0]) < MARKET_CACHE_TTL:
        return hit[1]

    result = {"breadth_pct": None, "breadth_bull": False, "breadth_bear": False, "breadth_mixed": False,
              "mkt_stage2": False, "mkt_stage4": False, "mkt_return": None, "index_return_3mo": None,
              "rates_falling": False, "rates_rising": False, "unavailable": []}

    symbols = BREADTH_SYMBOLS[key]
    above = ok = 0
    for bsym in symbols:
        try:
            bdf = download(bsym, "3mo")
        except DataUnavailable:
            continue
        if len(bdf) >= 50:
            ok += 1
            if float(bdf["Close"].iloc[-1]) > float(bdf["Close"].rolling(50).mean().iloc[-1]):
                above += 1
    if ok >= len(symbols) // 2:
        pct = above / ok * 100
        result.update(breadth_pct=round(pct, 1), breadth_bull=pct > 70, breadth_bear=pct < 30,
                      breadth_mixed=30 <= pct <= 70)
    else:
        result["unavailable"].append("market_breadth")

    try:
        mdf = download("^NSEI" if is_india else "^GSPC", "1y")
    except DataUnavailable:
        mdf = pd.DataFrame()
    if len(mdf) >= 200:
        close = mdf["Close"]
        mp, m50, m200 = float(close.iloc[-1]), float(close.rolling(50).mean().iloc[-1]), float(close.rolling(200).mean().iloc[-1])
        result["mkt_stage2"] = mp > m50 > m200
        result["mkt_stage4"] = mp < m50 < m200
        six, three = close.iloc[-126:], close.iloc[-63:]
        result["mkt_return"] = round((mp - float(six.iloc[0])) / float(six.iloc[0]) * 100, 1)
        result["index_return_3mo"] = (mp - float(three.iloc[0])) / float(three.iloc[0]) * 100
    else:
        result["unavailable"].append("index_regime")

    try:
        tnx = download("^TNX", "3mo", auto_adjust=False)
    except DataUnavailable:
        tnx = pd.DataFrame()
    if not tnx.empty:
        result["rates_falling"] = float(tnx["Close"].iloc[-1]) < float(tnx["Close"].iloc[0])
        result["rates_rising"]  = float(tnx["Close"].iloc[-1]) > float(tnx["Close"].iloc[0]) * 1.05
    else:
        result["unavailable"].append("interest_rates")

    _market_cache[key] = (now, result)
    return result

# ── abuse protection (no auth by design): per-client sliding-window limits on expensive or
# state-changing routes, and at most one universe scan at a time. In-process only, so it
# resets on restart and is per-instance; see ratelimit.py for the identity rules.
import functools
from ratelimit import RateLimiter, client_identity
_RATE_LIMITS = {               # path: (max requests, window seconds)
    "/predict": (60, 60), "/search": (120, 60), "/paper-trades/track": (20, 600),
    "/scan": (2, 600), "/top-opportunity": (2, 600), "/morning-scan": (3, 600),
    "/backtest": (20, 600), "/expectancy": (20, 600), "/should-trade": (20, 600),
}
# Name of ONE header a trusted proxy overwrites on every request ("" = trust none).
# Default "" (safe). CF-Connecting-IP on Render is UNVERIFIED; see SECURITY.md 4a before setting it.
# X-Forwarded-For is never trusted.
TRUSTED_CLIENT_IP_HEADER = os.environ.get("TRUSTED_CLIENT_IP_HEADER", "").strip()
_rate_limiter = RateLimiter(_RATE_LIMITS, max_identities=10_000)


@app.middleware("http")
async def _rate_limit(request, call_next):
    if request.method != "OPTIONS" and request.url.path in _RATE_LIMITS:
        ident = client_identity(request.client.host if request.client else None,
                                request.headers, TRUSTED_CLIENT_IP_HEADER)
        allowed, retry_after = _rate_limiter.check(ident, request.url.path)
        if not allowed:
            limit, window = _RATE_LIMITS[request.url.path]
            return JSONResponse(status_code=429, headers={"Retry-After": str(retry_after)},
                                content={"error": f"Rate limit: at most {limit} requests per {window}s for this endpoint"})
    return await call_next(request)


_scan_lock = threading.Lock()


def _single_flight(fn):
    """Universe scans fan out to ~300 analyses; refuse a second concurrent one."""
    @functools.wraps(fn)
    def wrapper(*a, **k):
        if not _scan_lock.acquire(blocking=False):
            return JSONResponse(status_code=429, content={"error": "A scan is already running; try again when it finishes"})
        try:
            return fn(*a, **k)
        finally:
            _scan_lock.release()
    return wrapper


app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in __import__("os").getenv("ALLOWED_ORIGINS", "https://stock-advisor-here.netlify.app,http://localhost:3000,http://localhost:5500,http://127.0.0.1:5500,http://localhost:8000").split(",") if o.strip()],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

# ── FII/DII Flow Cache ─────────────────────────────────────────────────
_fii_cache = {}
_fii_cache_time = 0

def get_delivery_pct(symbol):
    """
    NSE Delivery % — high delivery on up days = real buying
    Available only for Indian stocks
    """
    try:
        clean = symbol.replace(".NS", "")
        headers = {
            "User-Agent": "Mozilla/5.0",
            "Referer": "https://www.nseindia.com",
        }
        session = requests.Session()
        session.get("https://www.nseindia.com", headers=headers, timeout=5)
        url = f"https://www.nseindia.com/api/quote-equity?symbol={clean}&section=trade_info"
        res = session.get(url, headers=headers, timeout=5)
        data = res.json()
        delv_raw = data.get("marketDeptOrderBook", {}).get("tradeInfo", {}).get("deliveryToTradedQuantity")
        if delv_raw in (None, ""):
            return None
        delv_pct = float(delv_raw)
        return {
            "delivery_pct":    delv_pct,
            "delivery_high":   delv_pct > 60,   # 60%+ delivery = real buying
            "delivery_low":    delv_pct < 20,   # below 20% = speculation only
        }
    except Exception:
        return None

def get_pcr_data():
    """
    Fetch Put Call Ratio from NSE
    PCR > 1.2 = too many puts = contrarian BUY signal
    PCR < 0.7 = too many calls = complacency = caution
    PCR 0.7-1.2 = neutral
    """
    global _fii_cache
    try:
        headers = {
            "User-Agent": "Mozilla/5.0",
            "Accept": "application/json",
            "Referer": "https://www.nseindia.com",
        }
        session = requests.Session()
        session.get("https://www.nseindia.com", headers=headers, timeout=5)
        url = "https://www.nseindia.com/api/option-chain-indices?symbol=NIFTY"
        res = session.get(url, headers=headers, timeout=5)
        data = res.json()
        ce_oi = 0; pe_oi = 0
        for record in data.get("records", {}).get("data", []):
            if "CE" in record:
                ce_oi += record["CE"].get("openInterest", 0)
            if "PE" in record:
                pe_oi += record["PE"].get("openInterest", 0)
        if ce_oi <= 0:
            return None
        pcr = round(pe_oi / ce_oi, 2)
        return {
            "pcr":          pcr,
            "pcr_bullish":  pcr > 1.2,   # too many puts = contrarian buy
            "pcr_bearish":  pcr < 0.7,   # too many calls = complacency
            "pcr_neutral":  0.7 <= pcr <= 1.2,
            "total_ce_oi":  ce_oi,
            "total_pe_oi":  pe_oi,
        }
    except Exception:
        return None

def get_fii_dii_data():
    """
    Fetch FII/DII flow data from NSE
    Returns net FII and DII buying/selling for last 10 days
    """
    global _fii_cache, _fii_cache_time
    import time
    now = time.time()
    if _fii_cache and (now - _fii_cache_time) < 3600:
        return _fii_cache

    try:
        headers = {
            "User-Agent": "Mozilla/5.0",
            "Accept": "application/json",
            "Referer": "https://www.nseindia.com",
        }
        session = requests.Session()
        session.get("https://www.nseindia.com", headers=headers, timeout=5)
        url = "https://www.nseindia.com/api/fiidiiTradeReact"
        res = session.get(url, headers=headers, timeout=5)
        data = res.json()

        fii_net_list = []
        dii_net_list = []
        for row in data[:10]:
            try:
                fii_net = float(str(row.get("fiiNet", "0")).replace(",", ""))
                dii_net = float(str(row.get("diiNet", "0")).replace(",", ""))
                fii_net_list.append(fii_net)
                dii_net_list.append(dii_net)
            except:
                continue

        if not fii_net_list:
            return None
        result = {
            "fii_net_today":    fii_net_list[0] if fii_net_list else 0,
            "fii_net_5d":       sum(fii_net_list[:5]) if fii_net_list else 0,
            "dii_net_today":    dii_net_list[0] if dii_net_list else 0,
            "dii_net_5d":       sum(dii_net_list[:5]) if dii_net_list else 0,
            "fii_buying_streak": sum(1 for x in fii_net_list if x > 0),
            "fii_selling_streak": sum(1 for x in fii_net_list if x < 0),
        }
        _fii_cache = result
        _fii_cache_time = now
        return result
    except Exception:
        return None

def log_experiment(version, change, results):
    path = "experiments.csv"
    write_header = not os.path.isfile(path)
    with open(path, mode="a", newline="") as f:
        w = csv.writer(f)
        if write_header:
            w.writerow(["timestamp","version","change","return_pct","sharpe","win_rate","drawdown"])
        w.writerow([datetime.now(), version, change,
                    results.get("return_pct"), results.get("sharpe_ratio"),
                    results.get("win_rate"), results.get("max_drawdown")])

def prepare_features(df):
    if df is None or df.empty or "Close" not in df.columns:
        return pd.DataFrame()
    df = df.copy()
    # Defragment to fix PerformanceWarning
    df = df.copy()
    df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
    df.dropna(subset=["Close"], inplace=True)

    # ── Basic indicators ───────────────────────────────────────────────
    df["MA20"]  = df["Close"].rolling(20).mean()
    df["MA50"]  = df["Close"].rolling(50).mean()
    df["MA150"] = df["Close"].rolling(150).mean()
    df["MA200"] = df["Close"].rolling(200).mean()
    # MA200 trend — is it rising over last 21 days
    df["MA200_rising"] = df["MA200"] > df["MA200"].shift(21)
    # 52-week low for Minervini condition 6
    df["low_52w"]           = df["Low"].rolling(252).min()
    df["pct_from_52w_low"]  = (df["Close"] - df["low_52w"]) / df["low_52w"] * 100
    df["above_30pct_52w_low"] = df["pct_from_52w_low"] >= 30
    delta = df["Close"].diff()
    gain  = delta.clip(lower=0).rolling(14).mean()
    loss  = (-delta.clip(upper=0)).rolling(14).mean()
    df["RSI"]        = 100 - (100 / (1 + gain / loss))
    df["volatility"] = df["Close"].pct_change().rolling(10).std()
    df["momentum"]       = df["Close"].pct_change(10)
    df["momentum_short"] = df["Close"].pct_change(3)
    df["momentum_long"]  = df["Close"].pct_change(20)

    # ── ATR ────────────────────────────────────────────────────────────
    df["high_low"]   = df["High"] - df["Low"]
    df["high_close"] = abs(df["High"] - df["Close"].shift())
    df["low_close"]  = abs(df["Low"]  - df["Close"].shift())
    df["tr"]         = df[["high_low","high_close","low_close"]].max(axis=1)
    df["ATR"]        = df["tr"].rolling(14).mean()

    # ── ADX — Davey Entry #4 ───────────────────────────────────────────
    plus_dm  = df["High"].diff().clip(lower=0)
    minus_dm = (-df["Low"].diff()).clip(lower=0)
    _plus    = plus_dm.where(plus_dm > minus_dm, 0)
    _minus   = minus_dm.where(minus_dm > plus_dm, 0)
    atr14    = df["tr"].rolling(14).mean()
    plus_di  = 100 * (_plus.rolling(14).mean()  / atr14.replace(0, np.nan))
    minus_di = 100 * (_minus.rolling(14).mean() / atr14.replace(0, np.nan))
    dx       = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    df["ADX"]        = dx.rolling(14).mean()
    df["ADX_rising"] = df["ADX"] > df["ADX"].shift(3)

    # ── Bollinger Bands — Davey Entry #25 ─────────────────────────────
    bb_mid         = df["Close"].rolling(20).mean()
    bb_std         = df["Close"].rolling(20).std()
    df["BB_upper"] = bb_mid + 2 * bb_std
    df["BB_lower"] = bb_mid - 2 * bb_std
    df["BB_pos"]   = (df["Close"] - df["BB_lower"]) / (df["BB_upper"] - df["BB_lower"]).replace(0, np.nan)

    # ── Volume & Liquidity ─────────────────────────────────────────────
    df["vol_ma20"]         = df["Volume"].rolling(20).mean() if "Volume" in df.columns else 1e9
    df["vol_ratio"]        = df["Volume"] / df["vol_ma20"]   if "Volume" in df.columns else 1.0
    df["vol_breakout"]     = df["vol_ratio"] > 1.5   # Davey Entry #1
    df["vol_breakout_oneil"] = df["vol_ratio"] > 1.4 # O'Neil: 40% above

    # ── Money Flow Index — Davey Entry #23 ────────────────────────────
    if "Volume" in df.columns:
        tp            = (df["High"] + df["Low"] + df["Close"]) / 3
        raw_mf        = tp * df["Volume"]
        pos_flow      = raw_mf.where(tp > tp.shift(1), 0)
        neg_flow      = raw_mf.where(tp < tp.shift(1), 0)
        mfi_ratio     = pos_flow.rolling(14).sum() / neg_flow.rolling(14).sum().replace(0, np.nan)
        df["MFI"]     = 100 - (100 / (1 + mfi_ratio))
    else:
        df["MFI"] = 50.0

    # ── Stochastic Oscillator — Davey Entry #24 ───────────────────────
    lowest_14      = df["Low"].rolling(14).min()
    highest_14     = df["High"].rolling(14).max()
    df["stoch_k"]  = 100 * (df["Close"] - lowest_14) / (highest_14 - lowest_14).replace(0, np.nan)
    df["stoch_d"]  = df["stoch_k"].rolling(3).mean()

    # ── Range Contraction — Davey Entry #41 ───────────────────────────
    df["daily_range"]       = df["High"] - df["Low"]
    df["range_contracting"] = df["daily_range"] < df["daily_range"].shift(1)

    # ── Big Tail Bars — Davey Entry #36 ───────────────────────────────
    bar_range  = df["High"] - df["Low"]
    lower_tail = df["Close"] - df["Low"]
    upper_tail = df["High"] - df["Close"]
    df["bull_tail_bar"] = (
        (lower_tail > bar_range * 0.6) &
        (df["High"] >= df["High"].shift(1)) &
        (df["Close"] > df["Open"])
    )
    df["bear_tail_bar"] = (
        (upper_tail > bar_range * 0.6) &
        (df["Low"]  <= df["Low"].shift(1)) &
        (df["Close"] < df["Open"])
    )

    # ── RSI Divergence — Davey Entry #12 ──────────────────────────────
    df["price_high_10"]      = df["Close"].rolling(10).max()
    df["rsi_high_10"]        = df["RSI"].rolling(10).max()
    df["price_low_10"]       = df["Close"].rolling(10).min()
    df["rsi_low_10"]         = df["RSI"].rolling(10).min()
    df["bearish_divergence"] = (
        (df["Close"] >= df["price_high_10"] * 0.99) &
        (df["RSI"]   <= df["rsi_high_10"]   * 0.97)
    )
    df["bullish_divergence"] = (
        (df["Close"] <= df["price_low_10"]  * 1.01) &
        (df["RSI"]   >= df["rsi_low_10"]    * 1.03)
    )

    # ── Percentile Exit — Davey Exit #5 ───────────────────────────────
    def _pct_rank(x):
        return pd.Series(x).rank(pct=True).iloc[-1]
    df["close_pct_rank"] = df["Close"].rolling(5).apply(_pct_rank, raw=False)

    # ── Z-Score — Aldridge Chapter 13 ─────────────────────────────────
    rolling_mean = df["Close"].rolling(20).mean()
    rolling_std  = df["Close"].rolling(20).std()
    df["zscore"] = (df["Close"] - rolling_mean) / rolling_std.replace(0, np.nan)
    # ── VIX Fear Gauge — Implied Volatility proxy ─────────────────────
    # When VIX > 30 = extreme fear = market bottoms form here
    # When VIX < 15 = complacency = tops often form here
    # VIX spike + oversold stock = highest probability reversal setup
    # ── Tharp Market Type — 6 conditions ──────────────────────────────
    # Quiet vs Volatile = realized volatility vs its own average
    # Bull/Bear/Sideways = trend direction
    df["realized_vol_20"] = df["Close"].pct_change().rolling(20).std() * 100
    df["vol_avg_60"]      = df["realized_vol_20"].rolling(60).mean()
    df["is_volatile"]     = df["realized_vol_20"] > df["vol_avg_60"] * 1.3
    df["vol_spike"]       = df["realized_vol_20"] > df["vol_avg_60"] * 1.5
    df["vol_extreme"]     = df["realized_vol_20"] > df["vol_avg_60"] * 2.0

    df["vol_spike"] = df["realized_vol_20"] > df["realized_vol_20"].rolling(60).mean() * 1.5
    df["vol_extreme"] = df["realized_vol_20"] > df["realized_vol_20"].rolling(60).mean() * 2.0

    # ── O'Neil CANSLIM — L: Leader ────────────────────────────────────
    df["is_leader"] = (df["Close"] > df["MA50"]) & (df["momentum"] > 0)

    # ── O'Neil 52-Week High Filter ─────────────────────────────────────
    lookback = min(252, len(df))
    df["high_52w"]          = df["High"].rolling(lookback).max()
    df["low_52w"]           = df["Low"].rolling(lookback).min()
    df["pct_from_52w_high"] = (df["Close"] - df["high_52w"]) / df["high_52w"] * 100
    df["pct_from_52w_low"]  = (df["Close"] - df["low_52w"])  / df["low_52w"]  * 100
    df["near_52w_high"]     = df["pct_from_52w_high"] > -25
    df["above_30pct_52w_low"] = df["pct_from_52w_low"] >= 30

    # ── Cup with Handle Pattern — O'Neil ──────────────────────────────
    df["cup_depth"]    = (df["Close"].rolling(60).max() - df["Close"].rolling(60).min()) / df["Close"].rolling(60).max() * 100
    df["cup_forming"]  = (df["cup_depth"] > 15) & (df["cup_depth"] < 50)
    df["near_cup_high"] = df["Close"] > df["Close"].rolling(60).max().shift(5) * 0.95
    df["handle_tight"] = df["Close"].rolling(10).std() / df["Close"].rolling(10).mean() * 100 < 3
    df["cup_and_handle"] = (
        df["cup_forming"].shift(10) &
        df["near_cup_high"]         &
        df["handle_tight"]          &
        (df["vol_ratio"] > 1.4)
    )

    # ── Minervini Trend Template — all 8 conditions ───────────────────
    df["tt1"] = df["Close"] > df["MA150"]                          # above 150MA
    df["tt2"] = df["Close"] > df["MA200"]                          # above 200MA
    df["tt3"] = df["MA150"] > df["MA200"]                          # 150 above 200
    df["tt4"] = df["MA200_rising"]                                  # 200MA trending up
    df["tt5"] = df["MA50"]  > df["MA150"]                          # 50 above 150
    df["tt6"] = df["MA50"]  > df["MA200"]                          # 50 above 200
    df["tt7"] = df["Close"] > df["MA50"]                           # price above 50MA
    df["tt8"] = df["above_30pct_52w_low"]                          # 30%+ above 52w low
    df["tt9"] = df["pct_from_52w_high"] > -25                      # within 25% of 52w high
    # All 8 conditions = confirmed Stage 2 uptrend
    df["trend_template"] = (
        df["tt1"] & df["tt2"] & df["tt3"] & df["tt4"] &
        df["tt5"] & df["tt6"] & df["tt7"] & df["tt8"] & df["tt9"]
    )
    # Count how many conditions pass (0-9)
    df["trend_score"] = (
        df["tt1"].astype(int) + df["tt2"].astype(int) +
        df["tt3"].astype(int) + df["tt4"].astype(int) +
        df["tt5"].astype(int) + df["tt6"].astype(int) +
        df["tt7"].astype(int) + df["tt8"].astype(int) +
        df["tt9"].astype(int)
    )

    # ── Weinstein Stage Analysis ──────────────────────────────────────
    # Stage 2 = price above rising 30-week (150-day) MA
    df["weinstein_stage2"] = (
        (df["Close"] > df["MA150"]) &
        (df["MA150"] > df["MA150"].shift(10))  # MA150 rising
    )
    # Stage 4 = price below falling MA150 — never buy
    df["weinstein_stage4"] = (
        (df["Close"] < df["MA150"]) &
        (df["MA150"] < df["MA150"].shift(10))
    )

    # ── VCP — Volatility Contraction Pattern (Minervini) ─────────────
    # Range contracting = current 5-day range < 50% of 20-day range
    df["range_5d"]  = df["High"].rolling(5).max()  - df["Low"].rolling(5).min()
    df["range_20d"] = df["High"].rolling(20).max() - df["Low"].rolling(20).min()
    df["vcp_contracting"] = df["range_5d"] < (df["range_20d"] * 0.5)
    # Volume drying up at pivot = volume below 50-day average
    df["vol_ma50"] = df["Volume"].rolling(50).mean() if "Volume" in df.columns else 1e9
    df["vol_dry"]  = df["Volume"] < df["vol_ma50"]   if "Volume" in df.columns else False
    # VCP confirmed = range contracting AND volume drying up
    df["vcp_setup"] = df["vcp_contracting"] & df["vol_dry"]

    # ── O'Neil CANSLIM — I: Institutional Sponsorship proxy ───────────
    if "Volume" in df.columns:
        up_on_vol          = (df["Close"] > df["Close"].shift(1)) & (df["vol_ratio"] > 1.0)
        dn_on_vol          = (df["Close"] < df["Close"].shift(1)) & (df["vol_ratio"] > 1.0)
        df["accum_days"]   = up_on_vol.rolling(20).sum()
        df["distrib_days"] = dn_on_vol.rolling(20).sum()
        df["institutional_buying"] = df["accum_days"] > df["distrib_days"]
        # Distribution day counter — O'Neil M factor
        df["distrib_day"]       = (df["Close"] < df["Close"].shift(1)) & (df["Volume"] > df["Volume"].shift(1))
        df["distrib_count_25d"] = df["distrib_day"].rolling(25).sum()
    else:
        df["accum_days"]         = 10
        df["distrib_days"]       = 5
        df["institutional_buying"] = True
        df["distrib_day"]        = False
        df["distrib_count_25d"]  = 0

    # ── O'Neil CANSLIM — M: Follow-Through Day ────────────────────────
    df["rally_day"]      = df["Close"] > df["Close"].shift(1)
    df["rally_streak"]   = df["rally_day"].rolling(4).sum()
    df["follow_through"] = (df["rally_streak"] >= 4) & (df["vol_ratio"] > 1.0)


    # ── Alexander Elder — Triple Screen ───────────────────────────────
    # Screen 1: Weekly trend using MACD on weekly-equivalent data
    # Approximate weekly MACD using 5x daily periods
    ema12w = df["Close"].ewm(span=60, adjust=False).mean()   # 12 weeks
    ema26w = df["Close"].ewm(span=130, adjust=False).mean()  # 26 weeks
    macd_weekly     = ema12w - ema26w
    macd_signal_w   = macd_weekly.ewm(span=45, adjust=False).mean()
    df["macd_weekly_hist"]    = macd_weekly - macd_signal_w
    df["weekly_bull_tide"]    = df["macd_weekly_hist"] > 0       # weekly uptrend
    df["weekly_bear_tide"]    = df["macd_weekly_hist"] < 0       # weekly downtrend
    df["weekly_tide_rising"]  = df["macd_weekly_hist"] > df["macd_weekly_hist"].shift(1)
    df["weekly_tide_falling"] = df["macd_weekly_hist"] < df["macd_weekly_hist"].shift(1)

    # Screen 2: Daily wave — pullback within weekly trend
    # In bull tide: daily RSI below 40 = wave pulling back = opportunity
    # In bear tide: daily RSI above 60 = wave bouncing up = sell opportunity
    df["daily_wave_buy"]  = (df["weekly_bull_tide"]) & (df["RSI"] < 40)
    df["daily_wave_sell"] = (df["weekly_bear_tide"]) & (df["RSI"] > 60)

    # Screen 3: Entry trigger — price breaks above yesterday's high
    df["entry_trigger_buy"]  = df["Close"] > df["High"].shift(1)
    df["entry_trigger_sell"] = df["Close"] < df["Low"].shift(1)

    # Full Triple Screen BUY: weekly bull + daily pullback + price breakout
    df["triple_screen_buy"]  = (
        df["weekly_bull_tide"] &
        df["daily_wave_buy"]   &
        df["entry_trigger_buy"]
    )
    df["triple_screen_sell"] = (
        df["weekly_bear_tide"] &
        df["daily_wave_sell"]  &
        df["entry_trigger_sell"]
    )

    # ── Stan Weinstein — Stage Analysis ───────────────────────────────
    # Stage 2 = price above rising 30-week (150-day) MA = only buy here
    # Stage 4 = price below falling MA = never buy
    df["weinstein_ma150_rising"]  = df["MA150"] > df["MA150"].shift(10)
    df["weinstein_ma150_falling"] = df["MA150"] < df["MA150"].shift(10)
    df["weinstein_stage1"] = (
        (df["Close"] < df["MA150"] * 1.02) &
        (df["Close"] > df["MA150"] * 0.98) &
        (~df["weinstein_ma150_rising"])         # flat MA = basing
    )
    df["weinstein_stage2"] = (
        (df["Close"] > df["MA150"]) &
        df["weinstein_ma150_rising"]             # price above rising MA = advancing
    )
    df["weinstein_stage3"] = (
        (df["Close"] > df["MA150"]) &
        df["weinstein_ma150_falling"]            # price above but MA falling = topping
    )
    df["weinstein_stage4"] = (
        (df["Close"] < df["MA150"]) &
        df["weinstein_ma150_falling"]            # price below falling MA = declining
    )
    # Volume confirmation for Stage 2 breakout
    df["weinstein_breakout"] = (
        df["weinstein_stage2"] &
        (df["vol_ratio"] > 1.3)                 # volume above average on breakout
    )

    # ── Nicolas Darvas — Box Theory ───────────────────────────────────
    # Stock trades in a box (range). Breakout above box = BUY.
    # Box top = highest high of last 20 days
    # Box bottom = lowest low of last 20 days
    # Box is valid when price has been ranging (low volatility)
    df["box_top"]      = df["High"].rolling(20).max()
    df["box_bottom"]   = df["Low"].rolling(20).min()
    df["box_size"]     = (df["box_top"] - df["box_bottom"]) / df["box_bottom"] * 100
    df["box_tight"]    = df["box_size"] < 15          # box less than 15% wide = consolidating
    
    # ── Williams %R — Larry Williams ──────────────────────────────────
    # More sensitive than RSI — catches reversals earlier
    # -80 to -100 = oversold = BUY zone
    # -0  to -20  = overbought = SELL zone
    highest_14w = df["High"].rolling(14).max()
    lowest_14w  = df["Low"].rolling(14).min()
    df["williams_r"] = -100 * (highest_14w - df["Close"]) / (highest_14w - lowest_14w).replace(0, np.nan)
    df["williams_oversold"]   = df["williams_r"] < -80
    df["williams_overbought"] = df["williams_r"] > -20

    # ── Larry Williams — Volatility Breakout System ───────────────────
    # Entry = yesterday's close + (yesterday's range × 0.25)
    # If today's price breaks above this level = BUY signal
    # Simple but powerful — catches early momentum
    df["williams_range"]     = df["High"].shift(1) - df["Low"].shift(1)
    df["williams_buy_level"] = df["Close"].shift(1) + (df["williams_range"] * 0.25)
    df["williams_sell_level"]= df["Close"].shift(1) - (df["williams_range"] * 0.25)
    df["williams_vol_buy"]   = df["High"] > df["williams_buy_level"]
    df["williams_vol_sell"]  = df["Low"]  < df["williams_sell_level"]

    # ── Gap Up / Gap Down Detection ───────────────────────────────────
    # Gap up above resistance on volume = institutional buying
    # Gaps rarely fill in strong uptrends = momentum continuation
    # Gap down below support = institutional selling = avoid
    df["gap_up"]   = df["Open"] > df["High"].shift(1) * 1.01   # opens 1%+ above yesterday high
    df["gap_down"] = df["Open"] < df["Low"].shift(1)  * 0.99   # opens 1%+ below yesterday low
    df["gap_up_big"]   = df["Open"] > df["High"].shift(1) * 1.03  # 3%+ gap up = earnings/news
    df["gap_down_big"] = df["Open"] < df["Low"].shift(1)  * 0.97  # 3%+ gap down
    # Gap and hold = gap up then closes near high = strong
    df["gap_and_hold"] = (
        df["gap_up"] &
        (df["Close"] > df["Open"]) &      # closes above open
        (df["vol_ratio"] > 1.5)           # volume confirms
    )
    # Gap and fail = gap up then closes near low = trap
    df["gap_and_fail"] = (
        df["gap_up"] &
        (df["Close"] < df["Open"] * 0.99) &  # closes below open
        (df["vol_ratio"] > 1.5)
    )

    # ── 52-Week High Breakout — O'Neil strongest signal ───────────────
    # New 52-week high on heavy volume = institutional accumulation
    # Stocks at 52-week highs go higher 70% of the time
    df["new_52w_high"] = (
        (df["Close"] >= df["high_52w"] * 0.99) &  # within 1% of 52w high
        (df["vol_ratio"] > 1.5)                    # volume confirming
    )
    df["breakout_52w"] = (
        (df["Close"] > df["high_52w"].shift(1)) &  # breaks ABOVE previous 52w high
        (df["vol_ratio"] > 1.5)
    )

    df["darvas_breakout_up"]   = (
        (df["Close"] > df["box_top"].shift(1)) &       # breaks above previous box top
        df["box_tight"].shift(1) &                     # was in tight box
        (df["vol_ratio"] > 1.3)                        # volume confirms
    )
    df["darvas_breakout_down"] = (
        (df["Close"] < df["box_bottom"].shift(1)) &    # breaks below box bottom
        df["box_tight"].shift(1) &
        (df["vol_ratio"] > 1.3)
    )
    df["inside_box"] = (
        (df["Close"] < df["box_top"]) &
        (df["Close"] > df["box_bottom"]) &
        df["box_tight"]
    )

    # ── Jesse Livermore — Pivot Point System ──────────────────────────
    # Natural pivot points = where smart money enters/exits
    # Pivot high = high that is higher than 2 bars before and after
    # Pivot low  = low that is lower than 2 bars before and after
    # Price above pivot high = uptrend confirmed
    # Price at pivot low support = buy zone
    # causal pivots: a pivot at bar t-2 is only known after bars t-1 and t close
    _h2 = df["High"].shift(2)
    _l2 = df["Low"].shift(2)
    _ph = (_h2 > df["High"].shift(3)) & (_h2 > df["High"].shift(4)) & (_h2 > df["High"].shift(1)) & (_h2 > df["High"])
    _pl = (_l2 < df["Low"].shift(3)) & (_l2 < df["Low"].shift(4)) & (_l2 < df["Low"].shift(1)) & (_l2 < df["Low"])
    df["pivot_high"] = _h2.where(_ph)
    df["pivot_low"]  = _l2.where(_pl)
    df["pivot_high_filled"] = df["pivot_high"].ffill()
    df["pivot_low_filled"]  = df["pivot_low"].ffill()
    # Livermore: price above last pivot high = line of least resistance = BUY
    df["livermore_breakout"] = df["Close"] > df["pivot_high_filled"].shift(1)
    # Livermore: price near pivot low = natural support = buy zone
    df["livermore_support"]  = (
        (df["Close"] - df["pivot_low_filled"]) / df["pivot_low_filled"] * 100 < 3
    )
    # Livermore: never buy when price is between pivot high and pivot low (no direction)
    df["livermore_no_trade"] = (
        (df["Close"] < df["pivot_high_filled"]) &
        (df["Close"] > df["pivot_low_filled"] * 1.02)
    )

    for _m in ("20","50","150","200"):
        df[f"dist_MA{_m}"] = df["Close"] / df[f"MA{_m}"] - 1
    df["ATR_pct"] = df["ATR"] / df["Close"]
    df.dropna(subset=["RSI","MA20","MA50","ATR","ADX","BB_pos","MFI","stoch_k","zscore"], inplace=True)
    df = df.copy()  # defragment
    return df

def technical_score_from_raw(score):
    """Raw rule-engine sum -> 0-100. Keeps the original (score+12)/24 map for |score| <= 12;
    larger sums saturate at 0 or 100 instead of leaving the range."""
    return round(min(100.0, max(0.0, (score + 12) / 24 * 100)), 2)

@app.on_event("startup")
def load_models():
    """Load and validate the model bundle. Never trains or writes files: an invalid
    bundle leaves predictions disabled (/health -> 503) instead of serving a
    different model."""
    global dt_model, rf_model, lr_model, xgb_model, gb_model, scaler, explainer, FEATURE_COLS_SAVED, MODEL_STATE
    base = os.environ.get("MODEL_DIR") or os.path.dirname(os.path.abspath(__file__))
    try:
        b = load_bundle(base)
    except Exception as e:  # ModelBundleError, or anything unexpected: never crash startup, never retrain
        dt_model = rf_model = lr_model = xgb_model = gb_model = scaler = explainer = None
        FEATURE_COLS_SAVED = None
        MODEL_STATE = {"ok": False, "error": str(e)}
        print(f"❌ Model bundle invalid — predictions disabled: {e}")
        return
    dt_model, rf_model, lr_model = b["dt"], b["rf"], b["lr"]
    xgb_model, gb_model = b["xgb"], b["gb"]
    scaler, explainer = b["scaler"], b["explainer"]
    FEATURE_COLS_SAVED = b["feature_cols"]
    MODEL_STATE = {"ok": True, "error": None, "metadata": b["metadata"]}
    print(f"✅ Models loaded — {len(FEATURE_COLS_SAVED)} features: {FEATURE_COLS_SAVED}")

_EVIDENCE_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "evidence.json")


@app.get("/evidence")
def evidence():
    """Read-only evidence card: figures copied from EXPERIMENT_RESULTS.md / RESEARCH_REPORT.md."""
    import json as _json
    try:
        with open(_EVIDENCE_PATH, encoding="utf-8") as f:
            return _json.load(f)
    except (OSError, ValueError):
        return JSONResponse(status_code=404, content={"error": "evidence file not available on this deployment"})


@app.get("/health")
def health():
    body = {
        "status": "ok" if MODEL_STATE["ok"] else "unavailable",
        "models_ready": MODEL_STATE["ok"],
        "models_loaded": {
            "dt":  dt_model  is not None,
            "rf":  rf_model  is not None,
            "lr":  lr_model  is not None,
            "xgb": xgb_model is not None,
            "gb":  gb_model  is not None,
        },
        "model_error": MODEL_STATE["error"],
        "features": len(FEATURE_COLS_SAVED or []),
        "feature_names": FEATURE_COLS_SAVED,
        "bundle": MODEL_STATE.get("metadata"),
        "disclaimer": DISCLAIMER,
    }
    return body if MODEL_STATE["ok"] else JSONResponse(status_code=503, content=body)

_SEARCH_RE = re.compile(r"^[A-Za-z0-9 .&\-^]{1,40}$")
_yahoo_search_cache = {}          # query -> (time, results); insertion order = oldest first
_YAHOO_SEARCH_CACHE_MAX = 500
_yahoo_search_lock = threading.Lock()


def _yahoo_search(q):
    """Live Yahoo symbol search (equities/ETFs), cached 1h. Any failure -> [] so the
    built-in list still answers; failures are never turned into fake matches."""
    import time
    key = q.lower()
    with _yahoo_search_lock:                     # every cache access (read, write, evict) holds this lock
        hit = _yahoo_search_cache.get(key)
    if hit and time.time() - hit[0] < 3600:
        return hit[1]
    try:                                         # network call happens outside the lock
        quotes = yf.Search(q, max_results=10, news_count=0, lists_count=0, timeout=8, raise_errors=True).quotes or []
    except Exception as e:
        log.info("Yahoo search failed: %s", type(e).__name__)
        return []
    out = [{"symbol": x["symbol"], "name": x.get("longname") or x.get("shortname") or x["symbol"],
            "exchange": x.get("exchange"), "source": "yahoo"}
           for x in quotes if x.get("symbol") and x.get("quoteType") in ("EQUITY", "ETF")]
    with _yahoo_search_lock:
        _yahoo_search_cache.pop(key, None)
        _yahoo_search_cache[key] = (time.time(), out)
        while len(_yahoo_search_cache) > _YAHOO_SEARCH_CACHE_MAX:   # one entry per distinct query: bound it
            del _yahoo_search_cache[next(iter(_yahoo_search_cache))]
    return out


@app.get("/search")
def search_stock(query: str = Query(..., min_length=1, max_length=40)):
    q = query.strip()
    if not q or not _SEARCH_RE.match(q):
        raise AnalysisError(422, "Search text may only contain letters, digits, spaces and . & - ^")
    data = [
        {"symbol":"AAPL","name":"Apple"},{"symbol":"TSLA","name":"Tesla"},
        {"symbol":"MSFT","name":"Microsoft"},{"symbol":"NVDA","name":"Nvidia"},
        {"symbol":"META","name":"Meta"},{"symbol":"AMZN","name":"Amazon"},
        {"symbol":"GOOGL","name":"Google"},{"symbol":"NFLX","name":"Netflix"},
        {"symbol":"AMD","name":"AMD"},{"symbol":"INTC","name":"Intel"},
        {"symbol":"ORCL","name":"Oracle"},{"symbol":"ADBE","name":"Adobe"},
        {"symbol":"CRM","name":"Salesforce"},{"symbol":"PYPL","name":"PayPal"},
        {"symbol":"UBER","name":"Uber"},{"symbol":"LYFT","name":"Lyft"},
        {"symbol":"BA","name":"Boeing"},{"symbol":"WMT","name":"Walmart"},
        {"symbol":"DIS","name":"Disney"},{"symbol":"NKE","name":"Nike"},
        {"symbol":"PFE","name":"Pfizer"},{"symbol":"KO","name":"Coca Cola"},
        {"symbol":"PEP","name":"Pepsi"},{"symbol":"MCD","name":"McDonalds"},
        {"symbol":"RELIANCE.NS","name":"Reliance"},{"symbol":"TCS.NS","name":"TCS"},
        {"symbol":"INFY.NS","name":"Infosys"},{"symbol":"HDFCBANK.NS","name":"HDFC Bank"},
        {"symbol":"ICICIBANK.NS","name":"ICICI Bank"},{"symbol":"SBIN.NS","name":"SBI"},
        {"symbol":"LT.NS","name":"L&T"},{"symbol":"ITC.NS","name":"ITC"},
        {"symbol":"WIPRO.NS","name":"Wipro"},{"symbol":"AXISBANK.NS","name":"Axis Bank"},
        {"symbol":"MARUTI.NS","name":"Maruti"},{"symbol":"TATAMOTORS.NS","name":"Tata Motors"},
        {"symbol":"ADANIENT.NS","name":"Adani Ent"},{"symbol":"HCLTECH.NS","name":"HCL Tech"},
        {"symbol":"SUNPHARMA.NS","name":"Sun Pharma"},{"symbol":"TATASTEEL.NS","name":"Tata Steel"},
        {"symbol":"BAJFINANCE.NS","name":"Bajaj Finance"},{"symbol":"ASIANPAINT.NS","name":"Asian Paints"},
        {"symbol":"ONGC.NS","name":"ONGC"},{"symbol":"NTPC.NS","name":"NTPC"},
        {"symbol":"POWERGRID.NS","name":"PowerGrid"},{"symbol":"ADANIPORTS.NS","name":"Adani Ports"},
        {"symbol":"ULTRACEMCO.NS","name":"UltraTech Cement"},
    ]
    ql = q.lower()
    results = [dict(s, source="builtin") for s in data if ql in s["symbol"].lower() or ql in s["name"].lower()]
    seen = {r["symbol"] for r in results}
    for r in _yahoo_search(q):
        if r["symbol"] not in seen:
            results.append(r); seen.add(r["symbol"])
    return results[:20]


# ============================================================
# REPLACE YOUR ENTIRE predict() FUNCTION WITH THIS ONE.
# FIX 1 is applied: all market-context data (PCR, delivery, FII/DII,
# rates, breadth, RS, market stage, sector) is now computed ABOVE the
# decision engine, so L3d–L3h and the A+ rs_leader/sector conditions
# read real values instead of the optimistic defaults.
#
# NOTE: the morning-scan Stage-4 disqualifier (FIX 3) is a SEPARATE
# change inside quick_scan() in /morning-scan — NOT in this function.
# ============================================================

@app.get("/predict")
def predict(symbol: str = Query("AAPL"), track: bool = Query(False)):
    """Read-only analysis. `track` is accepted for backward compatibility but ignored:
    GET never changes paper-trading state. Use POST /paper-trades/track instead."""
    result = _analyze(normalize_symbol(symbol), track=False)
    if track:
        result["note"] = "track=true is ignored on GET; use POST /paper-trades/track"
    return result


@app.post("/paper-trades/track")
def track_paper_trade(symbol: str = Query(...)):
    """Explicit state-changing action: run the analysis with paper-trade tracking on.
    A paper trade is recorded only when the verdict is BUY or SELL. In-memory only."""
    sym = normalize_symbol(symbol)
    with _tracking_lock:
        before = len(paper_trades)
        snapshot = (copy.deepcopy(position_tracker), len(open_positions), last_trade_time)
        try:
            result = _analyze(sym, track=True)
        except BaseException:
            _restore_tracking(before, snapshot)    # a failed analysis must not leave partial state
            raise
        trade = paper_trades[-1] if len(paper_trades) > before else None
    return {"symbol": sym, "recorded": trade is not None, "trade": trade,
            "prediction": result["prediction"], "analysis": result}


def _restore_tracking(n_trades, snapshot):
    global last_trade_time
    tracker, n_open, last_time = snapshot
    del paper_trades[n_trades:]
    del open_positions[n_open:]
    position_tracker.clear(); position_tracker.update(tracker)
    last_trade_time = last_time


def _analyze(symbol, track=False):
    global last_trade_time, paper_trades, open_positions, position_tracker
    if not MODEL_STATE["ok"]:
        raise AnalysisError(503, "Model bundle unavailable; see /health")
    try:
        raw_df = fetch_history(symbol)
    except DataUnavailable as e:
        raise AnalysisError(e.status_code, e.message)
    unavailable = []

    # ── Sentiment (separate keyword-scoring service, then local news fallback) ──
    sentiment_available = True
    try:
        res = requests.get(SENTIMENT_URL, params={"symbol": symbol}, timeout=5)
        res.raise_for_status()
        body = res.json()
        if "error" in body or "score" not in body:
            raise ValueError("sentiment service error")
        sentiment_score = float(body["score"])
    except Exception:
        try:
            _news = yf.Ticker(symbol).news or []
            _bull = ["surge","soar","rally","jump","gain","beat","strong","growth","profit","upgrade","buy","record"]
            _bear = ["fall","drop","plunge","crash","loss","weak","miss","decline","cut","downgrade","sell","warn"]
            _scores = []
            for _a in _news[:10]:
                _c = _a.get("content") or _a        # newer yfinance nests fields under "content"
                _t = ((_c.get("title") or "") + " " + (_c.get("summary") or _c.get("description") or "")).lower()
                _b = sum(1 for w in _bull if w in _t)
                _br = sum(1 for w in _bear if w in _t)
                _tot = _b + _br
                _scores.append((_b - _br) / _tot if _tot > 0 else 0)
            if not _scores:
                raise ValueError("no news articles")
            sentiment_score = round(sum(_scores)/len(_scores), 3)
        except Exception:
            sentiment_score = 0; sentiment_available = False
            unavailable.append("sentiment")
    sentiment_score_norm = round((sentiment_score + 1) * 50, 2)   # 50 = neutral when unavailable

    # ── VIX Fear Gauge (India VIX for NSE symbols); unavailable -> no VIX signals ──
    vix = None
    for _vsym in (["^INDIAVIX", "^VIX"] if ".NS" in symbol else ["^VIX"]):
        try:
            _vdf = download(_vsym, "5d", auto_adjust=False)
        except DataUnavailable:
            continue
        if not _vdf.empty:
            vix = float(_vdf["Close"].iloc[-1]); break
    if vix is None:
        unavailable.append("vix")
    vix_extreme_fear  = vix is not None and vix > 35
    vix_high_fear     = vix is not None and vix > 25
    vix_neutral       = vix is not None and 15 <= vix <= 25
    vix_complacency   = vix is not None and vix < 15

    # ── Data (fetched at the top of _analyze) ─────────────────────────
    data_fresh = freshness(raw_df)
    df = raw_df.copy()
    df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
    df.dropna(inplace=True)
    df = prepare_features(df)
    if df is None or df.empty or len(df) < 60:
        raise AnalysisError(422, f"Not enough price history for {symbol} (about one year of daily bars is needed)")

    latest = df.iloc[-1]
    prev   = df.iloc[-2]

    price      = float(latest["Close"])
    ma20       = float(latest["MA20"])
    ma50       = float(latest["MA50"])
    rsi        = float(latest["RSI"])
    momentum   = float(latest["momentum"])
    volatility = float(latest["volatility"])
    atr        = float(latest["ATR"])

    # ── Davey indicators ───────────────────────────────────────────────
    # prepare_features() always produces every column read via latest.get() below
    # (tests/test_api_contracts.py::test_every_feature_read_by_analyze_is_produced), so the
    # fallback values are never used; boolean fallbacks are False so none can add credit.
    adx            = float(latest.get("ADX", 25))
    bb_pos         = float(latest.get("BB_pos", 0.5))
    bb_upper       = float(latest.get("BB_upper", price * 1.02))
    bb_lower       = float(latest.get("BB_lower", price * 0.98))
    mom_short      = float(latest.get("momentum_short", 0))
    mom_long       = float(latest.get("momentum_long", 0))
    close_pct_rank = float(latest.get("close_pct_rank", 0.5))
    vol_ratio      = float(latest.get("vol_ratio", 1.0))
    vol_spike      = bool(latest.get("vol_spike", False))
    vol_extreme    = bool(latest.get("vol_extreme", False))

    # ── Elder Triple Screen ───────────────────────────────────────────
    triple_screen_buy  = bool(latest.get("triple_screen_buy", False))
    triple_screen_sell = bool(latest.get("triple_screen_sell", False))
    weekly_bull_tide   = bool(latest.get("weekly_bull_tide", False))
    weekly_bear_tide   = bool(latest.get("weekly_bear_tide", False))
    weekly_tide_rising = bool(latest.get("weekly_tide_rising", False))
    daily_wave_buy     = bool(latest.get("daily_wave_buy", False))
    daily_wave_sell    = bool(latest.get("daily_wave_sell", False))

    # ── Weinstein Stage ───────────────────────────────────────────────
    weinstein_stage1   = bool(latest.get("weinstein_stage1", False))
    weinstein_stage2   = bool(latest.get("weinstein_stage2", False))
    weinstein_stage3   = bool(latest.get("weinstein_stage3", False))
    weinstein_stage4   = bool(latest.get("weinstein_stage4", False))
    weinstein_breakout = bool(latest.get("weinstein_breakout", False))
    cup_and_handle = bool(latest.get("cup_and_handle", False))
    bull_flag     = False
    double_bottom = False

    if len(df) >= 20:
        flag_pole  = float(df["Close"].pct_change(5).iloc[-6]) > 0.08
        flag_tight = float(df["Close"].pct_change().rolling(5).std().iloc[-1]) < 0.01
        bull_flag  = flag_pole and flag_tight and (momentum > 0)
        low1 = float(df["Low"].iloc[-20:-10].min())
        low2 = float(df["Low"].iloc[-10:].min())
        double_bottom = abs(low1 - low2) / low1 < 0.03

    new_52w_high  = bool(latest.get("new_52w_high", False))
    williams_r          = float(latest.get("williams_r", -50))
    williams_oversold   = bool(latest.get("williams_oversold", False))
    williams_overbought = bool(latest.get("williams_overbought", False))
    williams_vol_buy  = bool(latest.get("williams_vol_buy", False))
    williams_vol_sell = bool(latest.get("williams_vol_sell", False))
    gap_up        = bool(latest.get("gap_up", False))
    gap_down      = bool(latest.get("gap_down", False))
    gap_up_big    = bool(latest.get("gap_up_big", False))
    gap_and_hold  = bool(latest.get("gap_and_hold", False))
    gap_and_fail  = bool(latest.get("gap_and_fail", False))
    breakout_52w  = bool(latest.get("breakout_52w", False))

    # ── Darvas Box ────────────────────────────────────────────────────
    darvas_breakout_up   = bool(latest.get("darvas_breakout_up", False))
    darvas_breakout_down = bool(latest.get("darvas_breakout_down", False))
    inside_box           = bool(latest.get("inside_box", False))
    box_top              = float(latest.get("box_top", price))
    box_bottom           = float(latest.get("box_bottom", price))

    # ── Livermore Pivot ───────────────────────────────────────────────
    livermore_breakout = bool(latest.get("livermore_breakout", False))
    livermore_support  = bool(latest.get("livermore_support", False))
    livermore_no_trade = bool(latest.get("livermore_no_trade", False))
    pivot_high         = float(latest.get("pivot_high_filled", price))
    pivot_low          = float(latest.get("pivot_low_filled", price * 0.95))
    vol_breakout       = bool(latest.get("vol_breakout", False))
    adx_rising         = bool(latest.get("ADX_rising", False))
    bearish_divergence = bool(latest.get("bearish_divergence", False))
    bullish_divergence = bool(latest.get("bullish_divergence", False))
    range_contracting  = bool(latest.get("range_contracting", False))
    bull_tail_bar      = bool(latest.get("bull_tail_bar", False))
    bear_tail_bar      = bool(latest.get("bear_tail_bar", False))

    mfi            = float(latest.get("MFI", 50))
    mfi_oversold   = mfi < 20
    mfi_overbought = mfi > 80

    stoch_k          = float(latest.get("stoch_k", 50))
    stoch_d          = float(latest.get("stoch_d", 50))
    stoch_oversold   = stoch_k < 20 and stoch_d < 20
    stoch_overbought = stoch_k > 80 and stoch_d > 80

    zscore            = float(latest.get("zscore", 0))
    zscore_oversold   = zscore < -2.0
    zscore_overbought = zscore > 2.0

    is_leader          = bool(latest.get("is_leader", False))
    trend_template   = bool(latest.get("trend_template", False))
    trend_score      = int(latest.get("trend_score", 0))
    tt1 = bool(latest.get("tt1", False)); tt2 = bool(latest.get("tt2", False))
    tt3 = bool(latest.get("tt3", False)); tt4 = bool(latest.get("tt4", False))
    tt5 = bool(latest.get("tt5", False)); tt6 = bool(latest.get("tt6", False))
    tt7 = bool(latest.get("tt7", False)); tt8 = bool(latest.get("tt8", False))
    tt9 = bool(latest.get("tt9", False))

    vcp_setup        = bool(latest.get("vcp_setup", False))
    vcp_contracting  = bool(latest.get("vcp_contracting", False))
    vol_dry          = bool(latest.get("vol_dry", False))

    ma150 = float(latest.get("MA150", ma50))
    ma200 = float(latest.get("MA200", ma50))
    accum_days         = float(latest.get("accum_days", 0))
    distrib_days       = float(latest.get("distrib_days", 0))
    institutional_buying = bool(latest.get("institutional_buying", False))
    distribution_warning = distrib_days >= 5
    distrib_count      = float(latest.get("distrib_count_25d", 0))
    follow_through     = bool(latest.get("follow_through", False))
    market_top_warning = distrib_count >= 5
    near_52w_high      = bool(latest.get("near_52w_high", False))
    pct_from_52w       = float(latest.get("pct_from_52w_high", -10))

    # ── Lynch fundamentals (cached) ───────────────────────────────────
    import time
    # one cached (24h) snapshot replaces six separate yf.Ticker calls per request
    fundamentals = get_fundamentals(symbol)
    lynch_ticker = ticker = fundamentals
    lynch_info   = fundamentals.info or {}
    if not lynch_info:
        unavailable.append("fundamentals")

    try:
        pe_ratio      = float(lynch_info.get("trailingPE", 0) or 0)
        growth_rate   = float(lynch_info.get("earningsGrowth", 0) or 0) * 100
        peg_ratio = pe_ratio / growth_rate if (pe_ratio > 0 and growth_rate > 0) else 999
        peg_undervalued = 0 < peg_ratio < 1.0
        peg_fair        = 1.0 <= peg_ratio <= 2.0
        peg_overvalued  = peg_ratio > 2.0
        _de = lynch_info.get("debtToEquity")
        debt_to_equity = float(_de) / 100 if _de is not None else None
        debt_safe      = debt_to_equity is not None and debt_to_equity < 0.5
        debt_risky     = debt_to_equity is not None and debt_to_equity > 1.0
        debt_danger    = debt_to_equity is not None and debt_to_equity > 2.0
        total_cash     = float(lynch_info.get("totalCash", 0) or 0)
        shares_out     = float(lynch_info.get("sharesOutstanding", 1) or 1)
        cash_per_share = total_cash / shares_out if shares_out > 0 else 0
        cash_rich      = cash_per_share > (price * 0.3)
        shares_float   = float(lynch_info.get("floatShares", 0) or 0)
        shares_total   = float(lynch_info.get("sharesOutstanding", 0) or 0)
        buyback_signal = (shares_float > 0 and shares_total > 0 and shares_float < shares_total * 0.95)
        _rg = lynch_info.get("revenueGrowth")
        revenue_growth = float(_rg) * 100 if _rg is not None else None
        if revenue_growth is None: lynch_category = "UNKNOWN"
        elif revenue_growth >= 25: lynch_category = "FAST_GROWER"
        elif revenue_growth >= 10: lynch_category = "STALWART"
        elif revenue_growth >= 0:  lynch_category = "SLOW_GROWER"
        else:                      lynch_category = "DECLINING"
        _pm = lynch_info.get("profitMargins")
        profit_margin  = float(_pm) * 100 if _pm is not None else None
        margin_healthy = profit_margin is not None and profit_margin > 10
        margin_strong  = profit_margin is not None and profit_margin > 20
        _ip = lynch_info.get("heldPercentInsiders")
        insider_pct    = float(_ip) * 100 if _ip is not None else None
        insider_aligned = insider_pct is not None and insider_pct > 20
        insider_strong  = insider_pct is not None and insider_pct > 50
    except Exception as e:
        peg_ratio = 999; peg_undervalued = False; peg_fair = False; peg_overvalued = False
        debt_to_equity = None; debt_safe = False; debt_risky = False; debt_danger = False
        cash_per_share = 0; cash_rich = False; buyback_signal = False
        lynch_category = "UNKNOWN"; revenue_growth = None; profit_margin = None
        margin_healthy = False; margin_strong = False
        insider_pct = None; insider_aligned = False; insider_strong = False

    try:
        income = fundamentals.quarterly_financials
        if income is not None and not income.empty and "Net Income" in income.index:
            net_income = income.loc["Net Income"].dropna()
            if len(net_income) >= 5:
                q_latest    = float(net_income.iloc[0]); q_year_ago = float(net_income.iloc[4])
                eps_growth  = ((q_latest - q_year_ago) / abs(q_year_ago) * 100) if q_year_ago != 0 else 0
                q_prev      = float(net_income.iloc[1])
                q_prev_yago = float(net_income.iloc[5]) if len(net_income) > 5 else q_year_ago
                eps_growth_prev  = ((q_prev - q_prev_yago) / abs(q_prev_yago) * 100) if q_prev_yago != 0 else 0
                eps_accelerating = eps_growth > eps_growth_prev and eps_growth > 25
                eps_decelerating = eps_growth < eps_growth_prev * 0.5 and eps_growth_prev > 20
            else:
                eps_growth = 0; eps_accelerating = False; eps_decelerating = False
        else:
            eps_growth = 0; eps_accelerating = False; eps_decelerating = False
    except:
        eps_growth = 0; eps_accelerating = False; eps_decelerating = False

    try:
        earn_hist = fundamentals.earnings_history
        if earn_hist is not None and not earn_hist.empty:
            latest_earn = earn_hist.iloc[0]
            est   = float(latest_earn.get("epsEstimate", 0) or 0)
            actual_eps = float(latest_earn.get("epsActual", 0) or 0)
            if est != 0:
                surprise_pct = ((actual_eps - est) / abs(est)) * 100
                earnings_beat_big  = surprise_pct > 20
                earnings_miss_big  = surprise_pct < -20
            else:
                surprise_pct = 0; earnings_beat_big = False; earnings_miss_big = False
        else:
            surprise_pct = 0; earnings_beat_big = False; earnings_miss_big = False
    except:
        surprise_pct = 0; earnings_beat_big = False; earnings_miss_big = False

    try:
        rd_expense   = float(lynch_info.get("researchDevelopment", 0) or 0)
        total_rev    = float(lynch_info.get("totalRevenue", 1) or 1)
        rd_ratio     = (rd_expense / total_rev * 100) if total_rev > 0 else 0
        rd_investing = rd_ratio > 5
        rd_heavy     = rd_ratio > 10
        employees      = float(lynch_info.get("fullTimeEmployees") or 0)
        rev_per_emp    = (total_rev / employees) if employees > 0 else 0
        efficient_sales = rev_per_emp > 500_000
        op_cashflow  = float(lynch_info.get("operatingCashflow", 0) or 0)
        net_income   = float(lynch_info.get("netIncomeToCommon") or 0)
        cashflow_quality = (op_cashflow > net_income * 0.8) if net_income > 0 else False
        cashflow_danger  = (op_cashflow < net_income * 0.3) if net_income > 0 else False
        capex        = abs(float(lynch_info.get("capitalExpenditures", 0) or 0))
        capex_ratio  = (capex / total_rev * 100) if total_rev > 0 else 0
        investing_future = capex_ratio > 3
        free_cashflow    = op_cashflow - capex
        fcf_positive     = free_cashflow > 0
        fcf_strong       = free_cashflow > net_income * 0.8 if net_income > 0 else False
        fisher_score = sum([rd_investing, efficient_sales, cashflow_quality,
                            investing_future, fcf_positive, margin_healthy])
        fisher_outstanding = fisher_score >= 5
        fisher_good        = fisher_score >= 3
        fisher_weak        = fisher_score <= 1
    except:
        rd_ratio = 0; rd_investing = False; rd_heavy = False; efficient_sales = False
        cashflow_quality = False; cashflow_danger = False; capex_ratio = 0
        investing_future = False; free_cashflow = 0; fcf_positive = False; fcf_strong = False
        fisher_score = 0; fisher_outstanding = False; fisher_good = False; fisher_weak = False

    try:
        bs   = lynch_ticker.quarterly_balance_sheet
        rev  = lynch_ticker.quarterly_financials
        inventory_warning = False
        if (bs is not None and not bs.empty and rev is not None and not rev.empty and
            "Inventory" in bs.index and "Total Revenue" in rev.index):
            inv  = bs.loc["Inventory"].dropna()
            revs = rev.loc["Total Revenue"].dropna()
            if len(inv) >= 2 and len(revs) >= 2:
                inv_growth  = (float(inv.iloc[0]) - float(inv.iloc[1])) / abs(float(inv.iloc[1])) * 100 if float(inv.iloc[1]) != 0 else 0
                rev_growth2 = (float(revs.iloc[0]) - float(revs.iloc[1])) / abs(float(revs.iloc[1])) * 100 if float(revs.iloc[1]) != 0 else 0
                inventory_warning = inv_growth > (rev_growth2 + 20)
    except:
        inventory_warning = False

    try:
        annual = ticker.financials
        if annual is not None and not annual.empty and "Net Income" in annual.index:
            net_annual = annual.loc["Net Income"].dropna()
            if len(net_annual) >= 3:
                y0 = float(net_annual.iloc[0]); y1 = float(net_annual.iloc[1]); y2 = float(net_annual.iloc[2])
                annual_growth_ok   = (y0 > y1 > y2) and y0 > 0
                annual_growth_rate = ((y0 - y2) / abs(y2) * 50) if y2 != 0 else 0
            else:
                annual_growth_ok = False; annual_growth_rate = 0
        else:
            annual_growth_ok = False; annual_growth_rate = 0
        roe        = float(lynch_info.get("returnOnEquity", 0) or 0) * 100
        roe_strong = roe > 17
    except:
        annual_growth_ok = False; annual_growth_rate = 0
        roe = 0; roe_strong = False

    # ── ADX zones ─────────────────────────────────────────────────────
    adx_flat      = adx < 20
    adx_trending  = 20 <= adx <= 35
    adx_exhausted = adx > 40

    liquid = vol_ratio >= 0.5

    is_india = ".NS" in symbol
    mkt_data = get_cached_market_data(is_india)
    unavailable.extend(mkt_data["unavailable"])
    breadth_pct   = mkt_data["breadth_pct"]
    breadth_bull  = mkt_data["breadth_bull"]
    breadth_bear  = mkt_data["breadth_bear"]
    breadth_mixed = mkt_data["breadth_mixed"]
    mkt_stage2    = mkt_data["mkt_stage2"]
    mkt_stage4    = mkt_data["mkt_stage4"]
    mkt_return    = mkt_data["mkt_return"] or 0
    rates_falling = mkt_data["rates_falling"]
    rates_rising  = mkt_data["rates_rising"]

    # ── NSE-only context (PCR, delivery %, FII/DII). Failures stay neutral. ──
    pcr = None; pcr_bullish = pcr_bearish = False
    delivery_pct = None; delivery_high = delivery_low = False
    fii_net_today = fii_net_5d = dii_net_5d = 0
    fii_buying = fii_selling = fii_strong_buy = dii_supporting = False; fii_buying_days = 0
    if is_india:
        pcr_data = get_pcr_data()
        if pcr_data:
            pcr, pcr_bullish, pcr_bearish = pcr_data["pcr"], pcr_data["pcr_bullish"], pcr_data["pcr_bearish"]
        else:
            unavailable.append("nse_pcr")
        delv_data = get_delivery_pct(symbol)
        if delv_data:
            delivery_pct, delivery_high, delivery_low = delv_data["delivery_pct"], delv_data["delivery_high"], delv_data["delivery_low"]
        else:
            unavailable.append("nse_delivery")
        fii_data = get_fii_dii_data()
        if fii_data:
            fii_net_today   = fii_data["fii_net_today"]
            fii_net_5d      = fii_data["fii_net_5d"]
            dii_net_5d      = fii_data["dii_net_5d"]
            fii_buying      = fii_net_5d > 0
            fii_selling     = fii_net_5d < -500
            fii_strong_buy  = fii_net_5d > 2000
            dii_supporting  = dii_net_5d > 0
            fii_buying_days = fii_data["fii_buying_streak"]
        else:
            unavailable.append("nse_fii_dii")

    # ── Relative strength vs index over the last 63 trading days ──────
    rs_vs_index = 0; rs_leader = rs_laggard = False; rs_rating = 0
    idx_ret = mkt_data.get("index_return_3mo")
    if idx_ret is not None and len(raw_df) >= 63:
        _c = raw_df["Close"].iloc[-63:]
        stk_return  = (float(_c.iloc[-1]) - float(_c.iloc[0])) / float(_c.iloc[0]) * 100
        rs_vs_index = stk_return - idx_ret
        rs_leader   = rs_vs_index > 10
        rs_laggard  = rs_vs_index < -10
        rs_rating   = round(rs_vs_index, 1)
    else:
        unavailable.append("relative_strength")

    # ── Sector Rotation Filter (no sector data -> no sector credit) ───
    SECTOR_ETFS = {
        "AAPL":"XLK","MSFT":"XLK","GOOGL":"XLK","NVDA":"XLK","AMD":"XLK",
        "META":"XLK","INTC":"XLK","QCOM":"XLK","ADBE":"XLK","CRM":"XLK",
        "JPM":"XLF","GS":"XLF","MS":"XLF","BAC":"XLF","V":"XLF","MA":"XLF",
        "LLY":"XLV","UNH":"XLV","JNJ":"XLV","ABBV":"XLV","MRK":"XLV",
        "XOM":"XLE","CVX":"XLE","COP":"XLE",
        "WMT":"XLP","KO":"XLP","PEP":"XLP","PG":"XLP","MCD":"XLP",
        "BA":"XLI","CAT":"XLI","GE":"XLI","HON":"XLI","LMT":"XLI",
        "AMZN":"XLY","TSLA":"XLY","NKE":"XLY","HD":"XLY",
        "RELIANCE.NS":"^CNXENERGY","ONGC.NS":"^CNXENERGY","NTPC.NS":"^CNXENERGY",
        "HDFCBANK.NS":"^NSEBANK","ICICIBANK.NS":"^NSEBANK","SBIN.NS":"^NSEBANK",
        "AXISBANK.NS":"^NSEBANK","KOTAKBANK.NS":"^NSEBANK","BAJFINANCE.NS":"^NSEBANK",
        "TCS.NS":"^CNXIT","INFY.NS":"^CNXIT","WIPRO.NS":"^CNXIT",
        "HCLTECH.NS":"^CNXIT","TECHM.NS":"^CNXIT","PERSISTENT.NS":"^CNXIT",
        "SUNPHARMA.NS":"^CNXPHARMA","DRREDDY.NS":"^CNXPHARMA","CIPLA.NS":"^CNXPHARMA",
        "LUPIN.NS":"^CNXPHARMA","MANKIND.NS":"^CNXPHARMA",
        "TATASTEEL.NS":"^CNXMETAL","JSWSTEEL.NS":"^CNXMETAL","HINDALCO.NS":"^CNXMETAL",
        "MARUTI.NS":"^CNXAUTO","TATAMOTORS.NS":"^CNXAUTO","HEROMOTOCO.NS":"^CNXAUTO",
        "EICHERMOT.NS":"^CNXAUTO","BAJAJ-AUTO.NS":"^CNXAUTO",
    }
    sector_uptrend = sector_downtrend = sector_strong = sector_weak = False; sec_momentum = 0
    sector_etf = SECTOR_ETFS.get(symbol)
    if sector_etf:
        try:
            sec_df = download(sector_etf, "3mo")
        except DataUnavailable:
            sec_df = pd.DataFrame()
        if len(sec_df) >= 50:
            sec_ma20  = float(sec_df["Close"].rolling(20).mean().iloc[-1])
            sec_ma50  = float(sec_df["Close"].rolling(50).mean().iloc[-1])
            sec_price = float(sec_df["Close"].iloc[-1])
            sector_uptrend   = sec_price > sec_ma20 > sec_ma50
            sector_downtrend = sec_price < sec_ma20 < sec_ma50
            sec_momentum     = (sec_price - float(sec_df["Close"].iloc[0])) / float(sec_df["Close"].iloc[0]) * 100
            sector_strong    = sec_momentum > 5
            sector_weak      = sec_momentum < -5
        else:
            unavailable.append("sector")
    else:
        unavailable.append("sector_unmapped")


    prev_close      = float(prev["Close"])
    atr_breakout_up = price > (prev_close + 1.0 * atr)
    atr_breakout_dn = price < (prev_close - 1.0 * atr)

    bb_oversold   = bb_pos < 0.15
    bb_overbought = bb_pos > 0.85

    three_amigos_buy  = adx > 25 and rsi < 50 and mom_short > 0 and mom_long < 0
    three_amigos_sell = adx > 25 and rsi > 50 and mom_short < 0 and mom_long > 0

    if len(df) >= 3:
        h1 = float(df["High"].iloc[-2]); h2 = float(df["High"].iloc[-3])
        l1 = float(df["Low"].iloc[-2]);  l2 = float(df["Low"].iloc[-3])
        pullback_buy  = (h2 > h1) and (price > h2)
        pullback_sell = (l2 < l1) and (price < l2)
    else:
        pullback_buy = pullback_sell = False

    if len(df) >= 11:
        c0=float(df["Close"].iloc[-1]); c1=float(df["Close"].iloc[-2])
        c2=float(df["Close"].iloc[-3]); c3=float(df["Close"].iloc[-4])
        highest_10 = float(df["High"].iloc[-11:-1].max())
        lowest_10  = float(df["Low"].iloc[-11:-1].min())
        new_high_confirm = c0 > highest_10 and c0 > c1 and c0 > c3 and c1 > c2
        new_low_confirm  = c0 < lowest_10  and c0 < c1 and c0 < c3 and c1 < c2
    else:
        new_high_confirm = new_low_confirm = False

    if len(df) >= 4:
        c0=float(df["Close"].iloc[-1]); c1=float(df["Close"].iloc[-2])
        c2=float(df["Close"].iloc[-3]); c3=float(df["Close"].iloc[-4])
        three_up_closes   = c0 > c1 > c2 > c3
        three_down_closes = c0 < c1 < c2 < c3
    else:
        three_up_closes = three_down_closes = False

    pct_exit_long = close_pct_rank < 0.5

    tracker      = position_tracker.get(symbol, {})
    bars_held    = tracker.get("bars_held", 0)
    entry_price  = tracker.get("entry_price", price)
    peak_profit  = tracker.get("peak_profit", 0.0)
    direction    = tracker.get("direction", "")

    profit_pct           = ((price - entry_price) / entry_price * 100) if entry_price > 0 and direction == "BUY" else 0
    oneil_profit_target  = profit_pct >= 20
    oneil_hold_exception = profit_pct >= 20 and bars_held <= 3

    current_profit = (price - entry_price) if direction == "BUY" else (entry_price - price) if direction == "SELL" else 0.0
    if current_profit > peak_profit:
        peak_profit = current_profit
        if track and symbol in position_tracker:
            position_tracker[symbol]["peak_profit"] = peak_profit

    if peak_profit <= 0:
        gave_back_too_much = False
    elif peak_profit < atr * 1.0:
        gave_back_too_much = current_profit < peak_profit * 0.40 and bars_held > 3
    elif peak_profit < atr * 2.0:
        gave_back_too_much = current_profit < peak_profit * 0.60 and bars_held > 3
    else:
        gave_back_too_much = current_profit < peak_profit * 0.80 and bars_held > 3

    timed_exit_triggered = bars_held >= 10

    recent_high = float(df["High"].rolling(20).max().iloc[-2])
    recent_low  = float(df["Low"].rolling(20).min().iloc[-2])
    is_breakout_up   = price > recent_high
    is_breakout_down = price < recent_low
    valid_breakout_up   = is_breakout_up   and price > float(prev["High"]) and rsi > 50
    valid_breakout_down = is_breakout_down and price < float(prev["Low"])  and rsi < 50

    if   ma20 > ma50 and volatility > 0.01: regime = "TREND_UP"
    elif ma20 < ma50 and volatility > 0.01: regime = "TREND_DOWN"
    else:                                   regime = "RANGE"

    # ── ML ─────────────────────────────────────────────────────────────
    feat_cols = [
        "RSI","MA20","MA50","MA150","MA200",
        "momentum","momentum_short","volatility",
        "ATR","ADX","BB_pos","vol_ratio","zscore",
        "trend_score","MFI","stoch_k",
        "williams_r","darvas_breakout_up","livermore_breakout",
        "gap_and_hold","new_52w_high","breakout_52w"
    ]
    # Inputs come from features.py — the same code train.py used — never from the rule-engine frame.
    try:
        feat_df = latest_model_row(raw_df)
    except ValueError:
        raise AnalysisError(422, f"Not enough price history to compute the 22 model features for {symbol}")
    if feat_df.index[-1] != df.index[-1]:
        raise AnalysisError(422, "Latest bar is missing indicator values; try again after the next close")
    feat_cols = list(FEATURE_COLS_SAVED)
    features  = scaler.transform(feat_df[feat_cols].values)
    dt_pred  = dt_model.predict(features)[0]
    rf_pred  = rf_model.predict(features)[0]
    lr_pred  = lr_model.predict(features)[0]
    xgb_pred = xgb_model.predict(features)[0]
    dt_prob  = dt_model.predict_proba(features)[0][1]
    rf_prob  = rf_model.predict_proba(features)[0][1]
    lr_prob  = lr_model.predict_proba(features)[0][1]
    xgb_prob = xgb_model.predict_proba(features)[0][1]
    if gb_model is not None:
        gb_pred = gb_model.predict(features)[0]
        gb_prob = gb_model.predict_proba(features)[0][1]
    else:
        gb_pred = xgb_pred; gb_prob = xgb_prob

    score_ml = (dt_pred*model_weights["dt"] + rf_pred*model_weights["rf"] +
                lr_pred*model_weights["lr"] + xgb_pred*model_weights["xgb"] +
                gb_pred*model_weights["gb"])
    ml_confidence = round((dt_prob*model_weights["dt"] + rf_prob*model_weights["rf"] +
                           lr_prob*model_weights["lr"] + xgb_prob*model_weights["xgb"] +
                           gb_prob*model_weights["gb"]) * 100, 2)

    try:
        shap_values = np.asarray(explainer.shap_values(features))[0]
        shap_sorted = dict(sorted({feat_cols[i]: float(shap_values[i]) for i in range(len(feat_cols))}.items(),
                                   key=lambda x: abs(x[1]), reverse=True))
    except Exception as e:
        log.warning("SHAP failed for %s: %s", symbol, type(e).__name__)
        shap_sorted = None
        unavailable.append("shap")
    votes     = int(dt_pred + rf_pred + lr_pred + xgb_pred + gb_pred)
    total_models = 5
    agreement = f"{votes}/{total_models} models predict a top-30% 10-day relative return"

    # ── A+ Setup Score (now uses REAL rs_leader / sector_uptrend) ─────
    a_plus_conditions = sum([
        trend_score >= 7,
        weinstein_stage2,
        vcp_setup or darvas_breakout_up or breakout_52w,
        triple_screen_buy or livermore_breakout,
        eps_accelerating,
        fisher_score >= 4,
        rs_leader,
        sector_uptrend,
        gap_and_hold,
        weekly_bull_tide,
    ])
    a_plus_setup    = a_plus_conditions >= 5
    a_plus_score    = a_plus_conditions

    # ── Signals ────────────────────────────────────────────────────────
    signals, score = [], 0
    if ma20 > ma50: signals.append("MA20 > MA50 (Bullish)"); score += 1
    else:           signals.append("MA20 < MA50 (Bearish)"); score -= 1
    if rsi < 30:    signals.append("RSI Oversold"); score += 2
    elif rsi > 70:  signals.append("RSI Overbought"); score -= 2
    else:           signals.append("RSI Neutral")
    if momentum > 0: signals.append("Momentum Positive"); score += 1
    else:            signals.append("Momentum Negative"); score -= 1

    if adx_flat:       signals.append(f"ADX Low {adx:.1f} — Breakout Setup [Davey #4]"); score += 1
    elif adx_trending: signals.append(f"ADX Trending {adx:.1f} — Momentum Zone [Davey #4]")
    elif adx_exhausted: signals.append(f"ADX Exhausted {adx:.1f} — Avoid [Davey #4]"); score -= 2
    if bb_oversold:     signals.append("Near Bollinger Lower Band [Davey #25]"); score += 1
    elif bb_overbought: signals.append("Near Bollinger Upper Band [Davey #25]"); score -= 1
    if three_amigos_buy:   signals.append("Three Amigos BUY [Davey #27]"); score += 2
    elif three_amigos_sell: signals.append("Three Amigos SELL [Davey #27]"); score -= 2
    if pullback_buy:    signals.append("Quick Pullback Continuation [Davey #32]"); score += 2
    elif pullback_sell: signals.append("Quick Pullback SELL [Davey #32]"); score -= 2
    if new_high_confirm: signals.append("New High 4/4 Momentum Confirmed [Davey #37]"); score += 2
    elif new_low_confirm: signals.append("New Low 4/4 Momentum Confirmed [Davey #37]"); score -= 2
    if atr_breakout_up:  signals.append("ATR Significant Breakout UP [Davey #5]"); score += 1
    elif atr_breakout_dn: signals.append("ATR Significant Breakout DOWN [Davey #5]"); score -= 1
    if not liquid:       signals.append("LOW LIQUIDITY — Volume below average"); score -= 1
    if range_contracting: signals.append("Range Contracting — Breakout Setup [Davey #41]"); score += 1
    if bull_tail_bar:    signals.append("Bull Tail Bar — Institutional Rejection [Davey #36]"); score += 2
    if bear_tail_bar:    signals.append("Bear Tail Bar — Distribution Signal [Davey #36]"); score -= 2
    if mfi_oversold:     signals.append(f"MFI Oversold {mfi:.1f} — Institutional Buying [Davey #23]"); score += 2
    elif mfi_overbought: signals.append(f"MFI Overbought {mfi:.1f} — Institutional Selling [Davey #23]"); score -= 2
    if stoch_oversold:   signals.append(f"Stochastic Oversold {stoch_k:.1f} [Davey #24]"); score += 1
    elif stoch_overbought: signals.append(f"Stochastic Overbought {stoch_k:.1f} [Davey #24]"); score -= 1
    if vol_breakout:     signals.append("Volume Breakout 1.5x [Davey #1]"); score += 1
    if adx_rising:       signals.append("ADX Rising — Trend Strengthening [Davey #8]"); score += 1
    if bullish_divergence: signals.append("Bullish RSI Divergence [Davey #12]"); score += 2
    if bearish_divergence: signals.append("Bearish RSI Divergence [Davey #12]"); score -= 2
    if zscore_oversold:   signals.append(f"Z-Score Oversold {zscore:.2f} [Aldridge]"); score += 2
    elif zscore_overbought: signals.append(f"Z-Score Overbought {zscore:.2f} [Aldridge]"); score -= 2

    if eps_accelerating:   signals.append(f"EPS Accelerating +{eps_growth:.0f}% YoY [O'Neil C]"); score += 3
    if eps_decelerating:   signals.append("EPS Decelerating — Caution [O'Neil C]"); score -= 2
    if annual_growth_ok:   signals.append("3 Years Consecutive Earnings Growth [O'Neil A]"); score += 2
    if roe_strong:         signals.append(f"ROE {roe:.1f}% > 17% [O'Neil A]"); score += 1
    if institutional_buying: signals.append(f"Accumulation {accum_days:.0f} > Distribution {distrib_days:.0f} [O'Neil I]"); score += 2
    if distribution_warning: signals.append(f"⚠️ {distrib_days:.0f} Distribution Days [O'Neil M]"); score -= 3
    if market_top_warning: signals.append("⛔ 5+ Distribution Days — Market Top Warning [O'Neil M]"); score -= 3
    if follow_through:     signals.append("Follow-Through Day — Uptrend Confirmed [O'Neil M]"); score += 2
    if near_52w_high:      signals.append(f"Near 52W High ({pct_from_52w:.1f}%) [O'Neil N]"); score += 1
    else:                  signals.append(f"Far from 52W High ({pct_from_52w:.1f}%) — Avoid [O'Neil]"); score -= 1
    if is_leader:          signals.append("Outperforming Market — Leader [O'Neil L]"); score += 1
    if trend_template:
        signals.append(f"✅ Minervini Trend Template — ALL 8 CONDITIONS MET [{trend_score}/9]"); score += 4
    elif trend_score >= 6:
        signals.append(f"Trend Template Partial — {trend_score}/9 conditions [Minervini]"); score += 2
    elif trend_score >= 4:
        signals.append(f"Trend Template Weak — {trend_score}/9 conditions [Minervini]"); score += 0
    else:
        signals.append(f"❌ Trend Template FAILED — {trend_score}/9 [Minervini] — Avoid"); score -= 3

    if weinstein_stage2:
        signals.append("Stage 2 Uptrend — Weinstein Confirmed"); score += 2
    if weinstein_stage4:
        signals.append("⛔ Stage 4 Decline — Weinstein — Never Buy"); score -= 4
    if vcp_setup:
        signals.append("VCP Setup — Volatility Contracting + Volume Drying [Minervini]"); score += 3
    elif vcp_contracting:
        signals.append("Range Contracting — Partial VCP [Minervini]"); score += 1

    if peg_undervalued:
        signals.append(f"PEG {peg_ratio:.2f} — Undervalued vs Growth [Lynch]"); score += 3
    elif peg_fair:
        signals.append(f"PEG {peg_ratio:.2f} — Fairly Valued [Lynch]"); score += 1
    elif peg_overvalued and peg_ratio < 999:
        signals.append(f"PEG {peg_ratio:.2f} — Overvalued vs Growth [Lynch]"); score -= 2
    if debt_danger:
        signals.append(f"⛔ Debt/Equity {debt_to_equity:.2f} — DANGER ZONE [Lynch]"); score -= 4
    elif debt_risky:
        signals.append(f"⚠️ Debt/Equity {debt_to_equity:.2f} — High Debt [Lynch]"); score -= 2
    elif debt_safe:
        signals.append(f"Debt/Equity {debt_to_equity:.2f} — Safe Balance Sheet [Lynch]"); score += 1
    if lynch_category == "FAST_GROWER":
        signals.append(f"Fast Grower {revenue_growth:.0f}% Revenue Growth [Lynch]"); score += 2
    elif lynch_category == "STALWART":
        signals.append(f"Stalwart {revenue_growth:.0f}% Revenue Growth [Lynch]"); score += 1
    elif lynch_category == "SLOW_GROWER":
        signals.append(f"Slow Grower {revenue_growth:.0f}% — Weak Category [Lynch]"); score -= 1
    elif lynch_category == "DECLINING":
        signals.append(f"⛔ Declining Revenue {revenue_growth:.0f}% [Lynch]"); score -= 3
    if margin_strong:
        signals.append(f"Strong Margins {profit_margin:.1f}% — Pricing Power [Lynch]"); score += 2
    elif margin_healthy:
        signals.append(f"Healthy Margins {profit_margin:.1f}% [Lynch]"); score += 1
    if insider_strong:
        signals.append(f"Insider Ownership {insider_pct:.1f}% — Strong Alignment [Lynch]"); score += 2
    elif insider_aligned:
        signals.append(f"Insider Ownership {insider_pct:.1f}% [Lynch]"); score += 1
    if cash_rich:
        signals.append(f"Cash Rich — ₹{cash_per_share:.1f} per share [Lynch]"); score += 1
    if buyback_signal:
        signals.append("Share Buyback Detected — Management Confidence [Lynch]"); score += 1
    if inventory_warning:
        signals.append("⚠️ Inventory Growing Faster Than Revenue — Early Warning [Lynch]"); score -= 3

    if triple_screen_buy:
        signals.append("✅ Elder Triple Screen BUY — All 3 Timeframes Aligned [Elder]"); score += 4
    elif weekly_bull_tide and daily_wave_buy:
        signals.append("Elder Screen 1+2 BUY — Weekly Bull + Daily Pullback [Elder]"); score += 2
    elif weekly_bull_tide:
        signals.append("Elder Weekly Bull Tide — Trade Long Only [Elder]"); score += 1
    if triple_screen_sell:
        signals.append("✅ Elder Triple Screen SELL — All 3 Timeframes Aligned [Elder]"); score -= 4
    elif weekly_bear_tide and daily_wave_sell:
        signals.append("Elder Screen 1+2 SELL — Weekly Bear + Daily Bounce [Elder]"); score -= 2

    if weinstein_stage2:
        signals.append("Stage 2 Advancing — Weinstein Prime Buy Zone"); score += 3
    if weinstein_breakout:
        signals.append("Weinstein Stage 2 Breakout with Volume — Strongest Signal"); score += 2
    if cup_and_handle:
        signals.append("Cup and Handle Breakout [O'Neil]"); score += 3
    if weinstein_stage1:
        signals.append("Stage 1 Basing — Weinstein Wait for Breakout"); score += 0
    if weinstein_stage3:
        signals.append("⚠️ Stage 3 Topping — Weinstein Reduce Position"); score -= 2
    if weinstein_stage4:
        signals.append("⛔ Stage 4 Declining — Weinstein Never Buy"); score -= 4

    if fisher_outstanding:
        signals.append(f"⭐ Fisher Score {fisher_score}/6 — Outstanding Business Quality [Fisher]"); score += 4
    elif fisher_good:
        signals.append(f"Fisher Score {fisher_score}/6 — Good Business Quality [Fisher]"); score += 2
    elif fisher_weak:
        signals.append(f"Fisher Score {fisher_score}/6 — Weak Business Quality [Fisher]"); score -= 2
    if rd_heavy:
        signals.append(f"R&D {rd_ratio:.1f}% of Revenue — Heavy Moat Building [Fisher]"); score += 2
    elif rd_investing:
        signals.append(f"R&D {rd_ratio:.1f}% of Revenue — Investing in Future [Fisher]"); score += 1
    if cashflow_quality:
        signals.append("Cash Flow > Net Income — High Earnings Quality [Fisher]"); score += 2
    if cashflow_danger:
        signals.append("⚠️ Cash Flow << Net Income — Earnings Quality Risk [Fisher]"); score -= 3
    if fcf_strong:
        signals.append("Strong Free Cash Flow — Can Fund Growth Internally [Fisher]"); score += 1
    if efficient_sales:
        signals.append("High Revenue per Employee — Sales Efficiency [Fisher]"); score += 1

    if vix_extreme_fear:
        signals.append(f"🔥 VIX {vix:.1f} — Extreme Fear — Contrarian BUY Zone"); score += 3
    elif vix_high_fear:
        signals.append(f"⚠️ VIX {vix:.1f} — High Fear — Elevated Opportunity"); score += 1
    elif vix_complacency:
        signals.append(f"VIX {vix:.1f} — Complacency — Market Top Risk"); score -= 1
    if vol_extreme:
        signals.append("Volatility Extreme — Capitulation Setup"); score += 2
    elif vol_spike:
        signals.append("Volatility Spike — Potential Reversal Zone"); score += 1

    if len(df) >= 20:
        low1 = float(df["Low"].iloc[-20:-10].min())
        low2 = float(df["Low"].iloc[-10:].min())
        double_bottom = abs(low1 - low2) / low1 < 0.03 and price > max(float(df["Close"].iloc[-20:-10].max()), float(df["Close"].iloc[-10:].max())) * 0.98
    else:
        double_bottom = False

    if gap_and_hold:
        signals.append("🚀 Gap Up and Hold — Institutional Accumulation"); score += 4
    elif gap_up_big:
        signals.append(f"Gap Up 3%+ — News/Earnings Catalyst"); score += 3
    elif gap_up:
        signals.append("Gap Up — Monitor for Hold or Fail"); score += 1
    if gap_and_fail:
        signals.append("⚠️ Gap Up and Fail — Bull Trap Warning"); score -= 3
    if gap_down:
        signals.append("⛔ Gap Down — Institutional Selling"); score -= 2

    if williams_oversold:
        signals.append(f"Williams %R {williams_r:.0f} — Oversold BUY Zone [Williams]"); score += 2
    elif williams_overbought:
        signals.append(f"Williams %R {williams_r:.0f} — Overbought SELL Zone [Williams]"); score -= 2
    if williams_vol_buy and weekly_bull_tide:
        signals.append("Larry Williams Volatility Breakout BUY"); score += 2
    elif williams_vol_sell and weekly_bear_tide:
        signals.append("Larry Williams Volatility Breakdown SELL"); score -= 2

    if earnings_beat_big:
        signals.append(f"💥 Earnings Beat +{surprise_pct:.0f}% Surprise — Post-Earnings Drift"); score += 4
    if earnings_miss_big:
        signals.append(f"⚠️ Earnings Miss {surprise_pct:.0f}% — Avoid Post-Earnings"); score -= 3

    if ".NS" in symbol:
        if pcr_bullish:
            signals.append(f"🔥 PCR {pcr} — Extreme Fear in Options — Contrarian BUY [Zweig]"); score += 3
        elif pcr_bearish:
            signals.append(f"⚠️ PCR {pcr} — Extreme Greed in Options — Caution"); score -= 2
        elif pcr is not None:
            signals.append(f"PCR {pcr} — Neutral Options Sentiment")
    if ".NS" in symbol and delivery_high:
        signals.append(f"📦 Delivery {delivery_pct:.0f}% — Real Buying"); score += 2
    elif ".NS" in symbol and delivery_low:
        signals.append(f"⚠️ Delivery {delivery_pct:.0f}% — Speculation"); score -= 1

    if ".NS" in symbol:
        if fii_strong_buy and dii_supporting:
            signals.append(f"🔥 FII+DII Both Buying ₹{fii_net_5d:.0f}Cr — Double Confirmation"); score += 4
        elif fii_strong_buy:
            signals.append(f"FII Strong Buy ₹{fii_net_5d:.0f}Cr last 5 days"); score += 3
        elif fii_buying:
            signals.append(f"FII Net Buying ₹{fii_net_5d:.0f}Cr — Bullish Flow"); score += 2
        elif fii_selling:
            signals.append(f"⚠️ FII Net Selling ₹{fii_net_5d:.0f}Cr — Foreign Outflow"); score -= 3

    if breadth_bull:
        signals.append(f"✅ Market Breadth {breadth_pct:.0f}% above MA50 — Bull Market [Zweig]"); score += 2
    elif breadth_bear:
        signals.append(f"⛔ Market Breadth {breadth_pct:.0f}% above MA50 — Bear Market [Zweig]"); score -= 3
    elif breadth_mixed:
        signals.append(f"Market Breadth {breadth_pct:.0f}% — Mixed Market [Zweig]"); score -= 1
    if rates_falling:
        signals.append("💰 Interest Rates Falling — Zweig Monetary BUY"); score += 2
    elif rates_rising:
        signals.append("⚠️ Interest Rates Rising — Zweig Monetary Caution"); score -= 1

    if rs_leader:
        signals.append(f"⭐ RS Leader +{rs_rating}% vs Index — Outperforming [O'Neil]"); score += 3
    elif rs_laggard:
        signals.append(f"RS Laggard {rs_rating}% vs Index — Underperforming [O'Neil]"); score -= 2
    elif "relative_strength" not in unavailable:
        signals.append(f"RS Neutral {rs_rating}% vs Index")
    if mkt_stage2:
        signals.append(f"✅ Index Stage 2 +{mkt_return:.1f}% — Green Light"); score += 2
    elif mkt_stage4:
        signals.append(f"⛔ Index Stage 4 {mkt_return:.1f}% — Red Light"); score -= 3

    if sector_strong and sector_uptrend:
        signals.append(f"🚀 Sector Uptrend +{sec_momentum:.1f}% — Tide Rising"); score += 2
    elif sector_weak and sector_downtrend:
        signals.append(f"⚠️ Sector Downtrend {sec_momentum:.1f}% — Tide Falling"); score -= 2
    elif sector_downtrend:
        signals.append("Sector in Downtrend — Headwind"); score -= 1

    if breakout_52w:
        signals.append("🚀 NEW 52-Week High Breakout on Volume — Strongest O'Neil Signal"); score += 5
    elif new_52w_high:
        signals.append("Near 52-Week High with Volume — Breakout Imminent"); score += 3
    if bull_flag:
        signals.append("🚩 Bull Flag — Bulkowski 67% Success Rate"); score += 3
    if double_bottom:
        signals.append("🔄 Double Bottom — Bulkowski 64% Success Rate"); score += 3
    if darvas_breakout_up:
        signals.append("📦 Darvas Box Breakout UP — Smart Money Entry"); score += 4
    if darvas_breakout_down:
        signals.append("📦 Darvas Box Breakdown — Smart Money Exit"); score -= 3
    if inside_box:
        signals.append(f"Inside Darvas Box [{box_bottom:.0f}-{box_top:.0f}] — Coiling"); score += 1
    if livermore_breakout:
        signals.append("⚡ Livermore Pivot Breakout — Line of Least Resistance"); score += 3
    if livermore_support:
        signals.append(f"Livermore Natural Support at {pivot_low:.0f} — Buy Zone"); score += 2
    if livermore_no_trade:
        signals.append("Livermore: Price Between Pivots — No Clear Direction"); score -= 1

    if a_plus_setup:
        signals.append(f"⭐⭐⭐ A+ SETUP — {a_plus_score}/10 conditions — SIZE UP"); score += 5
    elif a_plus_score >= 3:
        signals.append(f"⭐ Good Setup — {a_plus_score}/10 conditions"); score += 2

    if three_up_closes:      signals.append("⚠️ 3 Consecutive Up Closes — Exit Signal [Davey #6]")
    if three_down_closes:    signals.append("⚠️ 3 Consecutive Down Closes — Exit Signal [Davey #6]")
    if timed_exit_triggered: signals.append(f"⚠️ Held {bars_held} days — Timed Exit [Davey #3]")
    if gave_back_too_much:   signals.append("⚠️ Gave back peak profit — Exit [Davey #8/#11]")
    if oneil_profit_target and not oneil_hold_exception:
        signals.append(f"💰 +{profit_pct:.1f}% Profit — O'Neil Take Profits Zone"); score += 0
    if oneil_hold_exception:
        signals.append(f"🚀 +{profit_pct:.1f}% in {bars_held} days — O'Neil Hold Exception (fast mover)")

    technical_score = technical_score_from_raw(score)
    confidence = composite_score(ml_confidence, technical_score, sentiment_score_norm)

    # ═══════════════════════════════════════════════════════════════════
    # DECISION ENGINE  (now reads REAL market data above)
    # ═══════════════════════════════════════════════════════════════════
    prediction = "HOLD"
    hold_reason = None          # first plain-words reason the rule engine did not issue a trade (display only)
    buy_confirmations = None

    if timed_exit_triggered:
        prediction = "HOLD"
        hold_reason = "timed exit triggered (held too long)"
        if track: position_tracker.pop(symbol, None)
    elif adx_exhausted:
        prediction = "HOLD"
        hold_reason = "trend exhausted (ADX)"
    elif weinstein_stage4:
        prediction = "HOLD"
        hold_reason = "Weinstein Stage 4 (downtrend)"
    elif weinstein_stage3 and regime == "TREND_UP":
        prediction = "HOLD"
        hold_reason = "Weinstein Stage 3 (topping)"
    elif weekly_bear_tide and regime == "TREND_UP":
        prediction = "HOLD"
        hold_reason = "weekly trend is bearish"
    elif sector_downtrend and regime == "TREND_UP" and not vix_extreme_fear:
        prediction = "HOLD"
        hold_reason = "sector is in a downtrend"
    elif rs_laggard and regime == "TREND_UP":
        prediction = "HOLD"
        hold_reason = "stock is a relative-strength laggard"
    elif breadth_bear:
        prediction = "HOLD"
        hold_reason = "market breadth is bearish"
    elif fii_selling and ".NS" in symbol and not vix_extreme_fear:
        prediction = "HOLD"
        hold_reason = "FII selling in the Indian market"
    elif mkt_stage4 and not vix_extreme_fear:
        prediction = "HOLD"
        hold_reason = "overall market is in Stage 4"
    elif (symbol in position_tracker and direction == "BUY" and
          price < position_tracker[symbol].get("entry_price", price) * 0.95):
        prediction = "HOLD"
        signals.append("⛔ Livermore: Never Average Down — Price Below Entry")
    elif debt_danger:
        prediction = "HOLD"
        hold_reason = "debt level flagged as dangerous"
    elif lynch_category == "DECLINING":
        prediction = "HOLD"
        hold_reason = "fundamentals classed as declining"
    elif cashflow_danger and prediction == "BUY":
        prediction = "HOLD"
        hold_reason = "cash flow flagged as dangerous"
    elif trend_score < 6 and regime == "TREND_UP":
        prediction = "HOLD"
        hold_reason = "trend template score below 6"
    elif not liquid:
        prediction = "HOLD"
        hold_reason = "low liquidity"
    else:
        if regime == "TREND_UP":
            if market_top_warning and a_plus_score < 7:
                prediction = "HOLD"
                hold_reason = "market top warning and A+ score below 7"
            else:
                buy_confirmations = 0
                if weinstein_stage2 and trend_score >= 7:
                    buy_confirmations += 1
                if vol_breakout and (valid_breakout_up or atr_breakout_up):
                    buy_confirmations += 1
                if adx_trending and adx_rising and rsi > 40 and rsi < 65:
                    buy_confirmations += 1
                if vcp_setup or darvas_breakout_up or breakout_52w or cup_and_handle:
                    buy_confirmations += 1
                if a_plus_score >= 5:
                    buy_confirmations += 1
                if not market_top_warning and (rs_leader or sector_uptrend):
                    buy_confirmations += 1
                if score_ml >= 0.55:
                    buy_confirmations += 1
                if buy_confirmations < 4:
                    hold_reason = f"only {buy_confirmations} of 7 buy confirmations met (4 needed)"
                if buy_confirmations >= 4:
                    prediction = "BUY"
                    signals.append(f"✅ {buy_confirmations}/7 Confirmations Met — Strong Setup")
        elif regime == "TREND_DOWN":
            sell = False
            if market_top_warning: sell = True
            if valid_breakout_down and (adx_flat or adx_trending) and atr_breakout_dn and vol_breakout: sell = True
            if three_amigos_sell and score_ml <= 0.5 and adx_rising: sell = True
            if pullback_sell and score_ml <= 0.5 and (adx_flat or adx_trending): sell = True
            if new_low_confirm and score_ml <= 0.4 and vol_breakout: sell = True
            if bearish_divergence and score_ml <= 0.5: sell = True
            if sell: prediction = "SELL"
        elif regime == "RANGE":
            if (rsi < 30 or bb_oversold) and mfi_oversold:        prediction = "BUY"
            elif (rsi > 70 or bb_overbought) and mfi_overbought:   prediction = "SELL"
            elif rsi < 30 and bb_oversold:                         prediction = "BUY"
            elif rsi > 70 and bb_overbought:                       prediction = "SELL"
            elif rsi < 30:                                         prediction = "BUY"
            elif rsi > 70:                                         prediction = "SELL"
            elif zscore_oversold and rsi < 40:                     prediction = "BUY"
            elif zscore_overbought and rsi > 60:                   prediction = "SELL"
            elif vix_extreme_fear and rsi < 40 and zscore_oversold: prediction = "BUY"

        if prediction == "BUY"  and three_down_closes:                   prediction = "HOLD"; hold_reason = "three consecutive down closes"
        if prediction == "SELL" and three_up_closes:                      prediction = "HOLD"
        if prediction == "BUY"  and pct_exit_long and bars_held > 5:     prediction = "HOLD"
        if gave_back_too_much:                                            prediction = "HOLD"; hold_reason = hold_reason or "gave back too much peak profit"
        if oneil_profit_target and not oneil_hold_exception:              prediction = "HOLD"; hold_reason = hold_reason or "profit target zone reached"
        if prediction == "BUY"  and bearish_divergence:                   prediction = "HOLD"; hold_reason = "bearish divergence"
        if prediction == "SELL" and bullish_divergence:                   prediction = "HOLD"

    # ── Time-of-day filter (skip volatile periods) ──────────────
    from datetime import datetime
    if prediction == "BUY" and not in_trading_window(symbol, _now_ist()):
        prediction = "HOLD"; hold_reason = "outside the optimal trading window for this market"
        signals.append("⏰ Outside optimal Indian trading window (10:30 AM - 3:00 PM IST, Mon-Fri)"
                       if ".NS" in symbol else
                       "⏰ Outside optimal US trading window (8:00 PM - 1:00 AM IST, US weekdays)")

    # O'Neil extended check
    if prediction == "BUY" and pct_from_52w > -2:
        prediction = "HOLD"; hold_reason = "stock is extended above its buy point"
        signals.append("⚠️ O'Neil: Stock Extended — More than 5% above buy point")
    climax_run = profit_pct >= 25 and bars_held <= 15
    if climax_run and prediction == "BUY":
        prediction = "HOLD"; hold_reason = "climax run (possible distribution)"
        signals.append("⚠️ Minervini: Climax Run — Smart Money Distributing")

    if confidence < 52:    prediction = "HOLD"; hold_reason = hold_reason or f"composite score {confidence} is below the 52 threshold"
    if volatility < 0.005: prediction = "HOLD"; hold_reason = hold_reason or "volatility too low"

    if symbol in position_tracker:
        ep  = position_tracker[symbol].get("entry_price", price)
        dir_p = position_tracker[symbol].get("direction", "")
        if dir_p == "BUY"  and (ep - price) / ep * 100 >= 8:
            prediction = "HOLD"; signals.append("⛔ 8% Hard Stop — O'Neil Rule")
            if track: position_tracker.pop(symbol, None)
        elif dir_p == "SELL" and (price - ep) / ep * 100 >= 8:
            prediction = "HOLD"; signals.append("⛔ 8% Hard Stop — O'Neil Rule")
            if track: position_tracker.pop(symbol, None)

    if prediction == "BUY"  and sentiment_score < -0.2: prediction = "HOLD"; hold_reason = "sentiment is negative"
    if prediction == "SELL" and sentiment_score >  0.2: prediction = "HOLD"

    last_trade_data = position_tracker.get("_last_trade", {})
    last_trade_date = last_trade_data.get("date", None)
    if track and last_trade_date:
        days_since = (datetime.now() - last_trade_date).days
        wait_days  = 5 if last_trade_data.get("result","none") == "loss" else 2
        if days_since < wait_days:
            prediction = "HOLD"

    trailing_stop_price = "-"
    if symbol in position_tracker and direction == "BUY":
        ep = position_tracker[symbol].get("entry_price", price)
        profit_pct_now = (price - ep) / ep * 100
        if profit_pct_now >= 40:   trailing_stop_price = round(price - 2.0 * atr, 2)
        elif profit_pct_now >= 30: trailing_stop_price = round(ep * 1.20, 2)
        elif profit_pct_now >= 20: trailing_stop_price = round(ep * 1.08, 2)
        elif profit_pct_now >= 10: trailing_stop_price = round(ep, 2)
        else:                      trailing_stop_price = round(ep - 1.5 * atr, 2)

    pyramid_signal = False; pyramid_note = ""
    if symbol in position_tracker and direction == "BUY":
        ep = position_tracker[symbol].get("entry_price", price)
        profit_now = (price - ep) / ep * 100
        if 10 <= profit_now < 20 and weinstein_stage2 and weekly_bull_tide:
            pyramid_signal = True; pyramid_note = f"Livermore: Add to winner +{profit_now:.1f}% — First Pyramid"
        elif 20 <= profit_now < 30 and trend_score >= 8:
            pyramid_signal = True; pyramid_note = f"Livermore: Second Pyramid +{profit_now:.1f}% — Strong trend"
    if pyramid_signal:
        signals.append(f"🔺 {pyramid_note}")

    if track and prediction in ("BUY","SELL"):
        last_trade_time = datetime.now()
        position_tracker[symbol] = {"bars_held": 0, "entry_price": price,
                                    "direction": prediction, "peak_profit": 0.0}
        position_tracker["_last_trade"] = {"date": datetime.now(), "result": "win", "symbol": symbol}
    elif track and symbol in position_tracker:
        position_tracker[symbol]["bars_held"] += 1

    # ── Trade plan (8% stop / 2R) ─────────────────────────────────────
    support    = float(df["Low"].rolling(20).min().iloc[-1])
    resistance = float(df["High"].rolling(20).max().iloc[-1])
    capital        = 100000
    if vol_extreme:    risk_per_trade = 0.01
    elif vol_spike:    risk_per_trade = 0.015
    elif a_plus_setup: risk_per_trade = 0.03
    else:              risk_per_trade = 0.02

    if prediction == "BUY":
        atr_value = float(latest.get("ATR", price * 0.02))
        entry = round(price, 2)
        stop_loss = round(entry - (2.0 * atr_value), 2)
        risk = entry - stop_loss
        # Variable target based on A+ score
        if a_plus_score >= 8:
            target = round(entry + (4.0 * risk), 2)  # 4R for A+
        elif a_plus_score >= 5:
            target = round(entry + (2.5 * risk), 2)  # 2.5R for good
        else:
            target = round(entry + (1.5 * risk), 2)  # 1.5R for weak
    elif prediction == "SELL":
        entry = round(price, 2)
        stop_loss = round(entry * 1.08, 2)
        target = round(entry * 0.84, 2)
    else:
        entry = stop_loss = target = "-"

    if prediction != "HOLD":
        risk_pu       = abs(entry - stop_loss)
        position_size = int((capital * risk_per_trade) / risk_pu) if risk_pu > 0 else 0
        capital_used  = round(position_size * entry, 2)
        rr            = round(abs(target - entry) / abs(entry - stop_loss), 2) if abs(entry - stop_loss) else 0
    else:
        position_size = capital_used = 0; rr = "-"

    if track and prediction in ("BUY","SELL"):
        trade = {"time": str(datetime.now()), "symbol": symbol, "prediction": prediction,
                 "price": round(price,2), "confidence": confidence, "regime": regime,
                 "target": target, "stop_loss": stop_loss, "position_size": position_size}
        paper_trades.append(trade); open_positions.append(trade)

    trend  = "Uptrend" if ma20 > ma50 else "Downtrend"
    reason = []
    if ma20 > ma50:      reason.append("Bullish trend")
    else:                reason.append("Bearish trend")
    if rsi < 30:         reason.append("RSI oversold")
    elif rsi > 70:       reason.append("RSI overbought")
    if momentum > 0:     reason.append("Positive momentum")
    if three_amigos_buy: reason.append("Three Amigos BUY [Davey]")
    if pullback_buy:     reason.append("Quick Pullback [Davey]")
    if new_high_confirm: reason.append("New High 4/4 [Davey]")
    if eps_accelerating: reason.append(f"EPS +{eps_growth:.0f}% [O'Neil]")
    if annual_growth_ok: reason.append("3Y earnings growth [O'Neil]")
    if not liquid:       reason.append("LOW LIQUIDITY")

    _shap_top = dict(list((shap_sorted or {}).items())[:3])
    _cal = _calibration_fields(ml_confidence / 100.0)
    _facts = build_facts(symbol, str(df.index[-1])[:10], ml_confidence, _cal["calibrated_probability"],
                         prediction, _shap_top)
    explain = generate_explanation(_facts)
    ai_available = explain["explanation_source"] == "llm_verified"
    ai_analysis  = (explain["explanation"] if ai_available else
                    "AI narrative unavailable (Groq not configured, not reachable, or its text failed number verification). "
                    "The reasons below are generated by the rule engine, not by an LLM.")
    ai_analysis += "\n\nReasons:\n" + ", ".join(reason)

    company    = lynch_info.get("longName") or lynch_info.get("shortName") or symbol
    best_model = max([("Decision Tree",dt_prob),("Random Forest",rf_prob),("Logistic",lr_prob),
                      ("XGBoost",xgb_prob),("Gradient Boosting",gb_prob)], key=lambda x: x[1])[0]

    return {
        "symbol": symbol, "sentiment_score": sentiment_score,
        "best_model": best_model,
        "company": company,
        "price": round(price, 2), "prediction": prediction, "confidence": confidence,
        "confidence_breakdown": {"ml_confidence": ml_confidence,
                                 "technical_score": technical_score, "agreement": agreement},
        "signals": signals,
        "trade_plan": {
            "entry": entry, "stop_loss": stop_loss, "target": target,
            "risk_reward": rr, "position_size": position_size, "capital_used": capital_used,
            "risk_per_trade_pct": int(risk_per_trade * 100),
            "r_risk":   round(abs(entry - stop_loss), 2) if prediction != "HOLD" else 0,
            "r_target": round(abs(target - entry) / abs(entry - stop_loss), 2) if prediction != "HOLD" and abs(entry - stop_loss) > 0 else 0,
            "tharp_note": f"Risk 1R to make {rr}R" if prediction != "HOLD" else "No trade",
            "no_entry_reason": (hold_reason or "Rule gate not met") if prediction == "HOLD" else None,
        },
        "ai_analysis": ai_analysis,
        "sentiment": {"score_raw": sentiment_score, "score_normalized": sentiment_score_norm},
        "breakout": {"recent_high": recent_high, "recent_low": recent_low,
                     "is_breakout_up": is_breakout_up, "is_breakout_down": is_breakout_down},
        "breakout_quality": {"valid_up": valid_breakout_up, "valid_down": valid_breakout_down},
        "fundamental": {
            "eps_growth": round(eps_growth, 2), "eps_accelerating": eps_accelerating,
            "eps_decelerating": eps_decelerating, "annual_growth_ok": annual_growth_ok,
            "roe": round(roe, 2), "roe_strong": roe_strong,
        },
        "davey_signals": {
            "trend_score_num": trend_score,
            "rsi": round(rsi, 2),
            "adx": round(adx,2),
            "adx_zone": "FLAT" if adx_flat else "TRENDING" if adx_trending else "EXHAUSTED",
            "three_amigos_buy": three_amigos_buy, "three_amigos_sell": three_amigos_sell,
            "pullback_buy": pullback_buy, "pullback_sell": pullback_sell,
            "new_high_confirm": new_high_confirm, "new_low_confirm": new_low_confirm,
            "atr_breakout_up": atr_breakout_up, "atr_breakout_dn": atr_breakout_dn,
            "bb_pos": round(bb_pos,3),
            "bb_zone": "OVERSOLD" if bb_oversold else "OVERBOUGHT" if bb_overbought else "NORMAL",
            "three_up_closes": three_up_closes, "three_down_closes": three_down_closes,
            "timed_exit": timed_exit_triggered, "bars_held": bars_held,
            "liquid": liquid, "vol_ratio": round(vol_ratio,2),
            "near_52w_high": near_52w_high, "pct_from_52w": round(pct_from_52w,2),
            "market_top_warning": market_top_warning, "follow_through": follow_through,
            "institutional_buying": institutional_buying,
            "trailing_stop": round(price-(2.0*atr),2) if prediction=="BUY" else round(price+(2.0*atr),2) if prediction=="SELL" else "-",
            "vix": _r(vix, 2),
            "vix_zone": "UNAVAILABLE" if vix is None else "EXTREME_FEAR" if vix_extreme_fear else "HIGH_FEAR" if vix_high_fear else "COMPLACENCY" if vix_complacency else "NEUTRAL",
            "triple_screen_buy": triple_screen_buy, "triple_screen_sell": triple_screen_sell,
            "weekly_bull_tide": weekly_bull_tide,
            "weinstein_stage": 1 if weinstein_stage1 else 2 if weinstein_stage2 else 3 if weinstein_stage3 else 4 if weinstein_stage4 else 0,
            "weinstein_breakout": weinstein_breakout,
            "lynch_data": {
                "peg_ratio": round(peg_ratio, 2) if peg_ratio < 999 else "N/A",
                "peg_zone": "UNKNOWN" if peg_ratio >= 999 else "UNDERVALUED" if peg_undervalued else "FAIR" if peg_fair else "OVERVALUED",
                "debt_to_equity": _r(debt_to_equity, 2),
                "debt_zone": "UNKNOWN" if debt_to_equity is None else "DANGER" if debt_danger else "RISKY" if debt_risky else "SAFE",
                "lynch_category": lynch_category, "revenue_growth": _r(revenue_growth, 1),
                "profit_margin": _r(profit_margin, 1), "insider_pct": _r(insider_pct, 1),
                "cash_per_share": round(cash_per_share, 2), "buyback_signal": buyback_signal,
                "inventory_warning": inventory_warning, "fisher_score": fisher_score,
                "fisher_quality": "OUTSTANDING" if fisher_outstanding else "GOOD" if fisher_good else "WEAK",
                "cashflow_quality": cashflow_quality, "rd_ratio": round(rd_ratio, 1),
                "free_cashflow": round(free_cashflow, 0),
            },
            "trend_template": trend_template, "trend_score": f"{trend_score}/9",
            "weinstein_stage2": weinstein_stage2, "weinstein_stage4": weinstein_stage4,
            "vcp_setup": vcp_setup, "ma150": round(ma150, 2), "ma200": round(ma200, 2),
            "sector_uptrend": sector_uptrend, "mkt_stage2": mkt_stage2, "mkt_stage4": mkt_stage4,
            "mkt_return": _r(mkt_data["mkt_return"], 1), "sector_momentum": round(sec_momentum, 1),
            "rs_vs_index": rs_rating, "rs_leader": rs_leader, "rs_laggard": rs_laggard,
            "pcr": pcr, "pcr_bullish": pcr_bullish, "pcr_bearish": pcr_bearish,
            "fii_net_5d": round(fii_net_5d, 0), "fii_buying": fii_buying,
            "fii_selling": fii_selling, "dii_supporting": dii_supporting,
            "gap_up": gap_up, "gap_down": gap_down, "gap_and_hold": gap_and_hold, "gap_and_fail": gap_and_fail,
            "breadth_pct": _r(breadth_pct, 1), "breadth_bull": breadth_bull, "breadth_bear": breadth_bear,
            "breakout_52w": breakout_52w, "earnings_beat_big": earnings_beat_big,
            "surprise_pct": round(surprise_pct, 1),
            "darvas_breakout_up": darvas_breakout_up, "darvas_inside_box": inside_box,
            "darvas_box_top": round(box_top, 2), "darvas_box_bottom": round(box_bottom, 2),
            "livermore_breakout": livermore_breakout, "livermore_support": livermore_support,
            "pivot_high": round(pivot_high, 2), "pivot_low": round(pivot_low, 2),
        },
        "models": {"decision_tree": "TOP30" if dt_pred==1 else "NOT_TOP30",
                   "random_forest": "TOP30" if rf_pred==1 else "NOT_TOP30",
                   "logistic": "TOP30" if lr_pred==1 else "NOT_TOP30",
                   "xgboost": "TOP30" if xgb_pred==1 else "NOT_TOP30",
                   "gradient_boosting": "TOP30" if gb_pred==1 else "NOT_TOP30"},
        "votes": int(votes), "regime": regime, "score": int(score),
        "a_plus_setup": a_plus_setup, "a_plus_score": a_plus_score,
        "pyramid_signal": pyramid_signal, "pyramid_note": pyramid_note,
        "explainability": shap_sorted,
        "market_structure": {"support": round(support,2), "resistance": round(resistance,2), "atr": round(atr,2)},
        "trailing_stop_price": trailing_stop_price,
        "profit_pct_current": round(profit_pct, 2),
        "ml_score": ml_confidence,
        **_cal,
        "explanation": explain["explanation"],
        "explanation_source": explain["explanation_source"],
        "explanation_label": explain["label"],
        "verification": explain["verification"],
        "technical_score": technical_score,
        "technical_score_raw": int(score),
        "score_definitions": SCORE_DEFINITIONS,
        "ai_available": ai_available,
        "ai_model": __import__("ai").groq_model() if ai_available else None,
        "shap_available": shap_sorted is not None,
        "data_quality": {"unavailable": sorted(set(unavailable)), "sentiment_available": sentiment_available,
                         "price_data": data_fresh},
        "tracked": bool(track),
        "disclaimer": DISCLAIMER,
    }

@app.get("/scan")
@_single_flight
def scan_opportunities():
    symbols = [
        # NIFTY 50
        "RELIANCE.NS","TCS.NS","HDFCBANK.NS","INFY.NS","ICICIBANK.NS",
        "HINDUNILVR.NS","ITC.NS","SBIN.NS","BHARTIARTL.NS","KOTAKBANK.NS",
        "LT.NS","AXISBANK.NS","MARUTI.NS","BAJFINANCE.NS","TITAN.NS",
        "ASIANPAINT.NS","WIPRO.NS","HCLTECH.NS","SUNPHARMA.NS","ONGC.NS",
        "NTPC.NS","POWERGRID.NS","TATASTEEL.NS","ADANIENT.NS","ADANIPORTS.NS",
        "JSWSTEEL.NS","ULTRACEMCO.NS","NESTLEIND.NS","DRREDDY.NS","BAJAJFINSV.NS",
        "DIVISLAB.NS","CIPLA.NS","TECHM.NS","GRASIM.NS","HEROMOTOCO.NS",
        "EICHERMOT.NS","BRITANNIA.NS","HAVELLS.NS","PIDILITIND.NS","DABUR.NS",
        "MARICO.NS","BERGEPAINT.NS","MUTHOOTFIN.NS","CHOLAFIN.NS",
        # NIFTY MIDCAP
        "PERSISTENT.NS","MPHASIS.NS","IRCTC.NS","RVNL.NS",
        "SUZLON.NS","RECLTD.NS","PFC.NS","IRFC.NS","HUDCO.NS",
        "CANBK.NS","BANKBARODA.NS","UNIONBANK.NS","TATACOMM.NS","HFCL.NS",
        "APOLLOHOSP.NS","FORTIS.NS","MAXHEALTH.NS","LUPIN.NS","TORNTPHARM.NS",
        "MANKIND.NS","AUROPHARMA.NS","IPCALAB.NS","ALKEM.NS","LAURUSLABS.NS",
        "TATAPOWER.NS","ADANIGREEN.NS","NHPC.NS","SJVN.NS","IREDA.NS",
        "JUBLFOOD.NS","WESTLIFE.NS","DEVYANI.NS","INDHOTEL.NS","EIHOTEL.NS",
        "NMDC.NS","HINDALCO.NS","VEDL.NS","COALINDIA.NS","SAIL.NS",
        "ICICIPRULI.NS","SBILIFE.NS","HDFCLIFE.NS","STARHEALTH.NS","HDFCAMC.NS",
        "ANGELONE.NS","CDSL.NS","CAMS.NS","KFINTECH.NS","360ONE.NS",
        "NYKAA.NS","POLICYBZR.NS","PAYTM.NS","DELHIVERY.NS",
        "NAUKRI.NS","INDIAMART.NS","TRENT.NS","DMART.NS","MCX.NS",
        "TATACHEM.NS","DEEPAKNTR.NS","NAVINFLUOR.NS","FINEORG.NS",
        "IRB.NS","KNRCON.NS","NBCC.NS","RITES.NS","PNCINFRA.NS",
        "RAILTEL.NS","KALYANKJIL.NS","SENCO.NS","TRENT.NS","APLAPOLLO.NS",
        "SUNTV.NS","ZEEL.NS","PVRINOX.NS","JUBLFOOD.NS","SAPPHIRE.NS",
        "IIFL.NS","FIVESTAR.NS","CREDITACC.NS","ARMANFIN.NS",
        "TORNTPOWER.NS","CESC.NS","RPOWER.NS","JPPOWER.NS","INDIGRID.NS",
        "MOIL.NS","NATIONALUM.NS","WELCORP.NS","RATNAMANI.NS","ASTRAL.NS",
        "POLYCAB.NS","KEI.NS","MOTHERSON.NS","BALKRISIND.NS",
        "APOLLOTYRE.NS","MRF.NS","CEATLTD.NS","JKTYRE.NS",
        "BIOCON.NS","GLAND.NS","GRANULES.NS","NATCOPHARM.NS","AJANTPHARM.NS",
        "PIIND.NS","RALLIS.NS","DHANUKA.NS","BAYER.NS","SUMICHEM.NS",
        # US MEGA CAP
        "AAPL","MSFT","GOOGL","AMZN","META","NVDA","TSLA","AMD","INTC","QCOM",
        "TXN","MU","AMAT","AVGO","KLAC","LRCX","MRVL","ARM","SMCI","DELL",
        "ORCL","NOW","ADBE","CRM","INTU","PANW","WDAY","SNOW","TEAM","HUBS",
        # US CLOUD + CYBER
        "PLTR","CRWD","NET","ZS","DDOG","MDB","GTLB","OKTA","ESTC","DOCN",
        # US CONSUMER TECH
        "NFLX","SPOT","RBLX","COIN","HOOD","SOFI","UBER","DASH","ABNB","BKNG",
        "EXPE","LYFT","AFRM","UPST","OPEN","ZILLOW",
        # US FINANCE
        "JPM","GS","MS","BAC","WFC","C","BLK","SCHW","AXP","V","MA","PYPL",
        # US HEALTHCARE
        "LLY","UNH","JNJ","ABBV","MRK","AMGN","VRTX","ISRG","REGN","MRNA",
        "BIIB","GILD","BMY","PFE","DXCM","SYK","MDT","BSX",
        # US CONSUMER
        "WMT","TGT","COST","HD","LOW","MCD","SBUX","NKE","LULU","TJX",
        "KO","PEP","PG","MDLZ","HSY","GIS","DG","DLTR",
        # US ENERGY + INDUSTRIAL
        "XOM","CVX","COP","SLB","HAL","BA","CAT","DE","GE","HON","MMM","LMT","RTX",
        # GLOBAL
        "TSM","ASML","NVO","BABA","JD","PDD","SONY","TM","SAP",
    ]

    if not MODEL_STATE["ok"]:
        return JSONResponse(status_code=503, content={"error": "Model bundle unavailable; see /health"})

    buy_signals = []
    errors      = []
    from concurrent.futures import ThreadPoolExecutor, as_completed

    def scan_one(s):
        try:
            res = _analyze(s, track=False)
            return {
                "symbol":        res["symbol"],
                "price":         res["price"],
                "prediction":    res["prediction"],
                "confidence":    res["confidence"],
                "a_plus_setup":  res.get("a_plus_setup", False),
                "a_plus_score":  res.get("a_plus_score", 0),
                "trend_score":   res["davey_signals"].get("trend_score", "0/9"),
                "weinstein":     res["davey_signals"].get("weinstein_stage", 0),
                "vcp":           res["davey_signals"].get("vcp_setup", False),
                "triple_screen": res["davey_signals"].get("triple_screen_buy", False),
                "darvas":        res["davey_signals"].get("darvas_breakout_up", False),
                "livermore":     res["davey_signals"].get("livermore_breakout", False),
                "breakout_52w":  res["davey_signals"].get("breakout_52w", False),
                "rs_leader":     res["davey_signals"].get("rs_leader", False),
                "mkt_stage2":    res["davey_signals"].get("mkt_stage2", True),
                "sector_up":     res["davey_signals"].get("sector_uptrend", True),
                "weekly_bull":   res["davey_signals"].get("weekly_bull_tide", False),
                "adx_zone":      res["davey_signals"].get("adx_zone", ""),
                "regime":        res["regime"],
                "eps_growth":    res["fundamental"].get("eps_growth", 0),
                "stop_loss":     res["trade_plan"].get("stop_loss", "-"),
                "target":        res["trade_plan"].get("target", "-"),
                "risk_reward":   res["trade_plan"].get("risk_reward", "-"),
            }
        except:
            return None

    with ThreadPoolExecutor(max_workers=15) as executor:
        futures = {executor.submit(scan_one, s): s for s in symbols}
        for future in as_completed(futures):
            result = future.result()
            if result:
                if result["prediction"] == "BUY":
                    buy_signals.append(result)
                else:
                    errors.append(futures[future])

    # Sort by A+ score first then confidence
    buy_signals.sort(key=lambda x: (x["a_plus_score"], x["confidence"]), reverse=True)

    # Filter A+ only signals separately
    a_plus_signals = [s for s in buy_signals if s["a_plus_setup"]]

    return {
        "scan_time":      str(datetime.now()),
        "total_scanned":  len(symbols),
        "buy_count":      len(buy_signals),
        "a_plus_count":   len(a_plus_signals),
        "error_count":    len(errors),
        "a_plus_signals": a_plus_signals,   # ← YOUR DAILY TRADES
        "buy_signals":    buy_signals,       # ← ALL BUY signals
        "top_pick":       a_plus_signals[0] if a_plus_signals else buy_signals[0] if buy_signals else None,
    }

@app.get("/top-opportunity")
@_single_flight
def top_opportunity():
    symbols = [
        # NIFTY 50
        "RELIANCE.NS","TCS.NS","HDFCBANK.NS","INFY.NS","ICICIBANK.NS",
        "HINDUNILVR.NS","ITC.NS","SBIN.NS","BHARTIARTL.NS","KOTAKBANK.NS",
        "LT.NS","AXISBANK.NS","MARUTI.NS","BAJFINANCE.NS","TITAN.NS",
        "ASIANPAINT.NS","WIPRO.NS","HCLTECH.NS","SUNPHARMA.NS","ONGC.NS",
        "NTPC.NS","POWERGRID.NS","TATASTEEL.NS","ADANIENT.NS","ADANIPORTS.NS",
        "JSWSTEEL.NS","ULTRACEMCO.NS","NESTLEIND.NS","DRREDDY.NS","BAJAJFINSV.NS",
        "DIVISLAB.NS","CIPLA.NS","TECHM.NS","GRASIM.NS","HEROMOTOCO.NS",
        "EICHERMOT.NS","BRITANNIA.NS","HAVELLS.NS","PIDILITIND.NS","DABUR.NS",
        "MARICO.NS","BERGEPAINT.NS","MUTHOOTFIN.NS","CHOLAFIN.NS",
        # NIFTY MIDCAP
        "PERSISTENT.NS","MPHASIS.NS","IRCTC.NS","RVNL.NS",
        "SUZLON.NS","RECLTD.NS","PFC.NS","IRFC.NS","HUDCO.NS",
        "CANBK.NS","BANKBARODA.NS","UNIONBANK.NS","TATACOMM.NS","HFCL.NS",
        "APOLLOHOSP.NS","FORTIS.NS","MAXHEALTH.NS","LUPIN.NS","TORNTPHARM.NS",
        "MANKIND.NS","AUROPHARMA.NS","IPCALAB.NS","ALKEM.NS","LAURUSLABS.NS",
        "TATAPOWER.NS","ADANIGREEN.NS","NHPC.NS","SJVN.NS","IREDA.NS",
        "JUBLFOOD.NS","WESTLIFE.NS","DEVYANI.NS","INDHOTEL.NS","EIHOTEL.NS",
        "NMDC.NS","HINDALCO.NS","VEDL.NS","COALINDIA.NS","SAIL.NS",
        "ICICIPRULI.NS","SBILIFE.NS","HDFCLIFE.NS","STARHEALTH.NS","HDFCAMC.NS",
        "ANGELONE.NS","CDSL.NS","CAMS.NS","KFINTECH.NS","360ONE.NS",
        "NYKAA.NS","POLICYBZR.NS","PAYTM.NS","DELHIVERY.NS",
        "NAUKRI.NS","INDIAMART.NS","TRENT.NS","DMART.NS","MCX.NS",
        "TATACHEM.NS","DEEPAKNTR.NS","NAVINFLUOR.NS","FINEORG.NS",
        "IRB.NS","KNRCON.NS","NBCC.NS","RITES.NS","PNCINFRA.NS",
        "RAILTEL.NS","KALYANKJIL.NS","SENCO.NS","TRENT.NS","APLAPOLLO.NS",
        "SUNTV.NS","ZEEL.NS","PVRINOX.NS","JUBLFOOD.NS","SAPPHIRE.NS",
        "IIFL.NS","FIVESTAR.NS","CREDITACC.NS","ARMANFIN.NS",
        "TORNTPOWER.NS","CESC.NS","RPOWER.NS","JPPOWER.NS","INDIGRID.NS",
        "MOIL.NS","NATIONALUM.NS","WELCORP.NS","RATNAMANI.NS","ASTRAL.NS",
        "POLYCAB.NS","KEI.NS","MOTHERSON.NS","BALKRISIND.NS",
        "APOLLOTYRE.NS","MRF.NS","CEATLTD.NS","JKTYRE.NS",
        "BIOCON.NS","GLAND.NS","GRANULES.NS","NATCOPHARM.NS","AJANTPHARM.NS",
        "PIIND.NS","RALLIS.NS","DHANUKA.NS","BAYER.NS","SUMICHEM.NS",
        # US MEGA CAP
        "AAPL","MSFT","GOOGL","AMZN","META","NVDA","TSLA","AMD","INTC","QCOM",
        "TXN","MU","AMAT","AVGO","KLAC","LRCX","MRVL","ARM","SMCI","DELL",
        "ORCL","NOW","ADBE","CRM","INTU","PANW","WDAY","SNOW","TEAM","HUBS",
        # US CLOUD + CYBER
        "PLTR","CRWD","NET","ZS","DDOG","MDB","GTLB","OKTA","ESTC","DOCN",
        # US CONSUMER TECH
        "NFLX","SPOT","RBLX","COIN","HOOD","SOFI","UBER","DASH","ABNB","BKNG",
        "EXPE","LYFT","AFRM","UPST","OPEN","ZILLOW",
        # US FINANCE
        "JPM","GS","MS","BAC","WFC","C","BLK","SCHW","AXP","V","MA","PYPL",
        # US HEALTHCARE
        "LLY","UNH","JNJ","ABBV","MRK","AMGN","VRTX","ISRG","REGN","MRNA",
        "BIIB","GILD","BMY","PFE","DXCM","SYK","MDT","BSX",
        # US CONSUMER
        "WMT","TGT","COST","HD","LOW","MCD","SBUX","NKE","LULU","TJX",
        "KO","PEP","PG","MDLZ","HSY","GIS","DG","DLTR",
        # US ENERGY + INDUSTRIAL
        "XOM","CVX","COP","SLB","HAL","BA","CAT","DE","GE","HON","MMM","LMT","RTX",
        # GLOBAL
        "TSM","ASML","NVO","BABA","JD","PDD","SONY","TM","SAP",
    ]
    if not MODEL_STATE["ok"]:
        return JSONResponse(status_code=503, content={"error": "Model bundle unavailable; see /health"})
    results = []
    for s in symbols:
        try:
            import signal as sig
            res = _analyze(s, track=False)
            if "confidence" in res and isinstance(res["confidence"], (int, float)):
                results.append({"symbol": res["symbol"], "confidence": res["confidence"],
                                 "prediction": res["prediction"]})
        except: continue
    results.sort(key=lambda x: x["confidence"], reverse=True)
    top5       = results[:5]
    total_conf = sum(s["confidence"] for s in top5) or 1
    capital    = 100000
    return {
        "total_capital": capital,
        "portfolio": [{"symbol": s["symbol"], "prediction": s["prediction"],
                        "confidence": s["confidence"],
                        "weight": round(s["confidence"]/total_conf, 3),
                        "capital_allocated": round(capital * s["confidence"]/total_conf, 2)}
                       for s in top5]
    }


@app.get("/backtest")
def backtest(symbol: str = "AAPL"):
    symbol = normalize_symbol(symbol)
    df = get_stock_data(symbol)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.loc[:, ~df.columns.duplicated()]
    if df.empty: return JSONResponse(status_code=404, content={"error": "No price data for symbol (invalid, delisted or provider unavailable)"})
    df = prepare_features(df)
    if len(df) < 150: return JSONResponse(status_code=422, content={"error": "Not enough data"})

    # ── Walk-forward split ────────────────────────────────────────────
    # Train on first 70% of data, test on last 30%
    # This gives HONEST accuracy — model never sees test data during training
    split      = int(len(df) * 0.70)
    train_df   = df.iloc[:split]
    test_df    = df.iloc[split:]

    # Train mini-model on this stock's own history
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler

    feat_cols  = ["RSI","MA20","MA50","momentum","volatility"]
    # Only use cols that exist
    feat_cols  = [c for c in feat_cols if c in train_df.columns]

    X_train    = train_df[feat_cols].values
    # Swing label — did price go up 2% in next 5 days
    y_train    = (train_df["Close"].shift(-5) > train_df["Close"] * 1.02).astype(int).values
    # Remove last 5 rows where label is NaN
    X_train    = X_train[:-5]
    y_train    = y_train[:-5]

    if len(X_train) < 50:
        return JSONResponse(status_code=422, content={"error": "Not enough training data"})

    sc_wf      = StandardScaler()
    X_train_sc = sc_wf.fit_transform(X_train)

    wf_model   = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
    wf_model.fit(X_train_sc, y_train)

    # ── Test on unseen data ───────────────────────────────────────────
    wins = losses = profit = 0
    trades_log = []

    for i in range(len(test_df) - 6):
        row      = test_df.iloc[i]
        feat     = row[feat_cols].values.reshape(1, -1)
        feat_sc  = sc_wf.transform(feat)
        pred     = wf_model.predict(feat_sc)[0]

        cur      = float(row["Close"])
        fut      = float(test_df.iloc[i + 5]["Close"])  # 5 days later
        actual   = 1 if fut > cur * 1.02 else 0

        if pred == actual: wins += 1
        else:              losses += 1

        # P&L with slippage
        slip = 0.002
        if pred == 1:
            change = (fut*(1-slip) - cur*(1+slip)) / (cur*(1+slip))
        else:
            change = (cur*(1-slip) - fut*(1+slip)) / (cur*(1-slip))

        pnl = 1000 * change
        profit += pnl
        trades_log.append(round(pnl, 2))

    total    = wins + losses
    if total == 0:
        return JSONResponse(status_code=422, content={"error": "No trades generated"})

    # ── Metrics ───────────────────────────────────────────────────────
    accuracy = round(wins / total * 100, 2)

    # Sharpe ratio
    arr      = np.array(trades_log)
    sharpe   = round(np.mean(arr) / np.std(arr), 2) if np.std(arr) > 0 else 0

    # Max drawdown
    peak     = cap_t = 10000.0
    dd       = 0.0
    for p in trades_log:
        cap_t += p
        peak   = max(peak, cap_t)
        dd     = min(dd, (cap_t - peak) / peak)

    # Profit factor
    gross_wins   = sum(p for p in trades_log if p > 0)
    gross_losses = abs(sum(p for p in trades_log if p < 0))
    profit_factor = round(gross_wins / gross_losses, 2) if gross_losses > 0 else None   # undefined without losses; never an invented number

    return {
        "symbol":         symbol,
        "method":         "Per-symbol 5-feature RandomForest trained on this symbol's first 70%, tested on the last 30% "
                          "(single chronological split). NOT the served 22-feature ensemble.",
        "win_rate":       accuracy,            # % of simulated trades that made money
        "accuracy":       accuracy,            # deprecated alias of win_rate (kept for API compatibility)
        "total_trades":   total,
        "wins":           wins,
        "losses":         losses,
        "profit":         round(profit, 2),
        "final_capital":  round(10000 + profit, 2),
        "sharpe_ratio":   sharpe,
        "max_drawdown":   round(dd * 100, 2),
        "profit_factor":  profit_factor,
        "train_rows":     split,
        "test_rows":      len(test_df),
        "honest_note":    "Out-of-sample for this mini-model only. Win rate is the share of simulated trades that made money; it is not classifier accuracy and not evidence of profitability. Costs are a flat 0.2% slippage per side.",
    }


_RETIRED = ("This endpoint was retired: it fed 5 features into the 22-feature model, so it either "
            "crashed or returned fabricated 0% results. See /model-stats for the stored walk-forward evaluation.")


@app.get("/simulate-profit")
def simulate_profit(symbol: str = "AAPL"):
    return JSONResponse(status_code=410, content={"error": _RETIRED})


WALK_FORWARD_RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "walk_forward_results.csv")
_WF_COLUMNS = ("year", "auc_ensemble", "auc_ATR_baseline", "ens_minus_ATR")


@app.get("/model-stats")
def model_stats(symbol: str = "AAPL"):
    """Stored out-of-sample walk-forward evaluation (walk_forward_results.csv, produced by
    walk_forward.py). Pooled over the training universe; not recomputed per request or per symbol.
    A missing or unreadable file is a 503, never a partial or invented summary."""
    unavailable = JSONResponse(status_code=503, content={"error": "walk-forward results not available"})
    try:
        wf = pd.read_csv(WALK_FORWARD_RESULTS)
    except Exception as e:
        log.warning("model-stats: cannot read walk-forward results (%s)", type(e).__name__)
        return unavailable
    if wf.empty or any(c not in wf.columns for c in _WF_COLUMNS) or wf[list(_WF_COLUMNS)].isna().any().any():
        log.warning("model-stats: walk-forward results file is incomplete")
        return unavailable
    years = wf.round(4).astype(object).where(wf.round(4).notna(), None).to_dict("records")
    return {
        "source": "walk_forward_results.csv (walk_forward.py)",
        "method": "Yearly walk-forward: retrain on all data before the year (14-day purge), test on that year. "
                  "4-model ensemble (DT, RF, LR, XGB) averaging predict_proba.",
        "target": "Top 30% of 10-trading-day forward returns across the universe on each date",
        "baseline": "Rank stocks by ATR_pct (plain volatility)",
        "metric_note": "AUC is a ranking metric (0.5 = random ordering); it is not accuracy.",
        "years": years,
        "summary": {
            "years_tested": len(wf),
            "mean_auc_ensemble": round(float(wf["auc_ensemble"].mean()), 4),
            "mean_auc_volatility_baseline": round(float(wf["auc_ATR_baseline"].mean()), 4),
            "years_ensemble_auc_above_baseline": int((wf["auc_ensemble"] > wf["auc_ATR_baseline"]).sum()),
            "years_ensemble_beats_baseline_excess_return": int((wf["ens_minus_ATR"] > 0).sum()),
        },
        "conclusion": "No demonstrated edge over the plain-volatility baseline.",
        "symbol_note": "Evaluation is pooled across the training universe; the symbol parameter is ignored.",
    }


@app.get("/portfolio-backtest")
def portfolio_backtest(mode: str = "simple"):
    return JSONResponse(status_code=410, content={"error": _RETIRED})

@app.get("/morning-scan")
@_single_flight
def morning_scan():
    """
    Fast morning scan — returns only BUY signal stock names
    Use this instead of /scan for speed
    """
    symbols = [
        # NIFTY 50 — Large Cap
        "RELIANCE.NS","TCS.NS","HDFCBANK.NS","INFY.NS","ICICIBANK.NS",
        "HINDUNILVR.NS","ITC.NS","SBIN.NS","BHARTIARTL.NS","KOTAKBANK.NS",
        "LT.NS","AXISBANK.NS","MARUTI.NS","BAJFINANCE.NS","TITAN.NS",
        "ASIANPAINT.NS","WIPRO.NS","HCLTECH.NS","SUNPHARMA.NS","ONGC.NS",
        "NTPC.NS","POWERGRID.NS","TATASTEEL.NS","ADANIENT.NS","ADANIPORTS.NS",
        "JSWSTEEL.NS","ULTRACEMCO.NS","NESTLEIND.NS","DRREDDY.NS","BAJAJFINSV.NS",
        "DIVISLAB.NS","CIPLA.NS","TECHM.NS","GRASIM.NS","HEROMOTOCO.NS",
        "EICHERMOT.NS","BRITANNIA.NS","HAVELLS.NS","PIDILITIND.NS","DABUR.NS",
        "MARICO.NS","COALINDIA.NS","HINDALCO.NS","VEDL.NS",
        # NIFTY MIDCAP 150
        "PERSISTENT.NS","MPHASIS.NS","IRCTC.NS","RVNL.NS",
        "SUZLON.NS","RECLTD.NS","PFC.NS","IRFC.NS","HUDCO.NS",
        "CANBK.NS","BANKBARODA.NS","UNIONBANK.NS","TATACOMM.NS","HFCL.NS",
        "APOLLOHOSP.NS","FORTIS.NS","MAXHEALTH.NS","LUPIN.NS","TORNTPHARM.NS",
        "MANKIND.NS","AUROPHARMA.NS","IPCALAB.NS","ALKEM.NS","LAURUSLABS.NS",
        "TATAPOWER.NS","ADANIGREEN.NS","NHPC.NS","SJVN.NS","IREDA.NS",
        "JUBLFOOD.NS","INDHOTEL.NS","NMDC.NS","BERGEPAINT.NS","MUTHOOTFIN.NS",
        "CHOLAFIN.NS","ICICIPRULI.NS","SBILIFE.NS","HDFCLIFE.NS","HDFCAMC.NS",
        "ANGELONE.NS","CDSL.NS","CAMS.NS","NAUKRI.NS",
        "TRENT.NS","DMART.NS","MCX.NS","TATACHEM.NS","DEEPAKNTR.NS",
        "POLYCAB.NS","KEI.NS","ASTRAL.NS","RATNAMANI.NS","APLAPOLLO.NS",
        "BALKRISIND.NS","MOTHERSON.NS","APOLLOTYRE.NS","MRF.NS","CEATLTD.NS",
        "BIOCON.NS","GLAND.NS","GRANULES.NS","NATCOPHARM.NS","AJANTPHARM.NS",
        "PIIND.NS","NAVINFLUOR.NS","FINEORG.NS","SUMICHEM.NS",
        "IRB.NS","KNRCON.NS","NBCC.NS","RITES.NS","PNCINFRA.NS",
        "RAILTEL.NS","TORNTPOWER.NS","CESC.NS","INDIGRID.NS",
        "MOIL.NS","NATIONALUM.NS","WELCORP.NS","JKTYRE.NS",
        "IIFL.NS","FIVESTAR.NS","CREDITACC.NS",
        "KFINTECH.NS","360ONE.NS","NYKAA.NS","POLICYBZR.NS","PAYTM.NS",
        "DELHIVERY.NS","INDIAMART.NS","SAPPHIRE.NS",
        # NIFTY SMALLCAP — high momentum targets
        "RVNL.NS","IRFC.NS","HUDCO.NS","HFCL.NS","RAILTEL.NS",
        "SJVN.NS","IREDA.NS","NBCC.NS","RITES.NS","PNCINFRA.NS",
        "KALYANKJIL.NS","SENCO.NS","WESTLIFE.NS","DEVYANI.NS","EIHOTEL.NS",
        "RPOWER.NS","JPPOWER.NS","SAIL.NS","NMDC.NS","MOIL.NS",
        "TATACHEM.NS","DEEPAKNTR.NS","FINEORG.NS","NAVINFLUOR.NS",
        "IPCALAB.NS","LAURUSLABS.NS","GRANULES.NS","NATCOPHARM.NS","AJANTPHARM.NS",
        "WELCORP.NS","RATNAMANI.NS","JKTYRE.NS","CEATLTD.NS","APOLLOTYRE.NS",
        "MOTHERSON.NS","APLAPOLLO.NS","BALKRISIND.NS",
        "CREDITACC.NS","ARMANFIN.NS","FIVESTAR.NS","CHOLAFIN.NS","MUTHOOTFIN.NS",
        "SUNTV.NS","ZEEL.NS","PVRINOX.NS","INDHOTEL.NS","WESTLIFE.NS",
        "IRB.NS","KNRCON.NS","INDIGRID.NS",
        # BANKING & FINANCE
        "HDFCBANK.NS","ICICIBANK.NS","SBIN.NS","KOTAKBANK.NS","AXISBANK.NS",
        "BAJFINANCE.NS","BAJAJFINSV.NS","CHOLAFIN.NS","MUTHOOTFIN.NS",
        "ICICIPRULI.NS","SBILIFE.NS","HDFCLIFE.NS","HDFCAMC.NS",
        "ANGELONE.NS","CDSL.NS","CAMS.NS","KFINTECH.NS","360ONE.NS",
        "IIFL.NS","FIVESTAR.NS","CREDITACC.NS","ARMANFIN.NS",
        "CANBK.NS","BANKBARODA.NS","UNIONBANK.NS","INDIANB.NS","FEDERALBNK.NS",
        "IDFCFIRSTB.NS","BANDHANBNK.NS","AUBANK.NS","RBLBANK.NS",
        # IT & TECH
        "TCS.NS","INFY.NS","WIPRO.NS","HCLTECH.NS","TECHM.NS",
        "PERSISTENT.NS","MPHASIS.NS","OFSS.NS",
        "TATAELXSI.NS","KPITTECH.NS","ZENSARTECH.NS",
        # PHARMA
        "SUNPHARMA.NS","DRREDDY.NS","CIPLA.NS","LUPIN.NS","MANKIND.NS",
        "AUROPHARMA.NS","IPCALAB.NS","ALKEM.NS","LAURUSLABS.NS","BIOCON.NS",
        "GLAND.NS","GRANULES.NS","NATCOPHARM.NS","AJANTPHARM.NS","TORNTPHARM.NS",
        "DIVISLAB.NS","ABBOTINDIA.NS","PFIZER.NS","SANOFI.NS",
        # AUTO
        "MARUTI.NS","HEROMOTOCO.NS","EICHERMOT.NS","BAJAJ-AUTO.NS",
        "MOTHERSON.NS","BALKRISIND.NS","APOLLOTYRE.NS","MRF.NS","CEATLTD.NS","JKTYRE.NS",
        # INFRA & PSU
        "LT.NS","NTPC.NS","POWERGRID.NS","TATAPOWER.NS","ADANIGREEN.NS",
        "NHPC.NS","SJVN.NS","IREDA.NS","RVNL.NS","IRFC.NS","HUDCO.NS",
        "NBCC.NS","RITES.NS","PNCINFRA.NS","RAILTEL.NS","IRB.NS",
        "RECLTD.NS","PFC.NS","TORNTPOWER.NS","CESC.NS","INDIGRID.NS",
        # CONSUMER
        "HINDUNILVR.NS","ITC.NS","NESTLEIND.NS","BRITANNIA.NS","DABUR.NS",
        "MARICO.NS","PIDILITIND.NS","ASIANPAINT.NS","BERGEPAINT.NS",
        "JUBLFOOD.NS","WESTLIFE.NS","DEVYANI.NS","TRENT.NS","DMART.NS",
        # METALS
        "TATASTEEL.NS","JSWSTEEL.NS","HINDALCO.NS","VEDL.NS","COALINDIA.NS",
        "NMDC.NS","MOIL.NS","NATIONALUM.NS","WELCORP.NS","SAIL.NS",
        
        # US MEGA CAP TECH
        "AAPL","MSFT","GOOGL","AMZN","META","NVDA","TSLA","AMD","QCOM",
        "INTC","TXN","MU","AMAT","AVGO","KLAC","LRCX","MRVL","ARM","SMCI",
        "ORCL","NOW","ADBE","CRM","INTU","WDAY","TEAM","HUBS","SNOW","DELL",
        # US CLOUD + CYBER
        "PLTR","CRWD","NET","ZS","DDOG","MDB","GTLB","OKTA","ESTC","DOCN",
        "PANW","FTNT","S","TENB","RPM",
        # US CONSUMER TECH
        "NFLX","SPOT","RBLX","COIN","HOOD","SOFI","UBER","DASH","ABNB","BKNG",
        "EXPE","LYFT","AFRM","UPST","ETSY","PINS","SNAP","RDDT",
        # US FINANCE
        "JPM","GS","MS","BAC","WFC","C","BLK","SCHW","AXP","V","MA","PYPL",
        "COIN","HOOD","SOFI","NU","AFRM",
        # US HEALTHCARE + BIOTECH
        "LLY","UNH","JNJ","ABBV","MRK","AMGN","VRTX","ISRG","REGN","MRNA",
        "BIIB","GILD","BMY","PFE","DXCM","SYK","MDT","BSX","ILMN","ALGN",
        "INCY","EXEL","NKTR","RARE",
        # US CONSUMER
        "WMT","TGT","COST","HD","LOW","MCD","SBUX","NKE","LULU","TJX",
        "KO","PEP","PG","MDLZ","HSY","GIS","DG","DLTR","ULTA",
        "ROST","BURL","ANF","AEO",
        # US ENERGY
        "XOM","CVX","COP","SLB","HAL","EOG","MPC","VLO","PSX",
        "OXY","DVN","FANG","APA",
        # US INDUSTRIAL + DEFENCE
        "BA","CAT","DE","GE","HON","MMM","LMT","RTX","NOC","GD",
        "ITW","EMR","ROK","PH","CMI","TDG","HWM","TXT",
        # US SEMICONDUCTOR
        "NVDA","AMD","INTC","AVGO","QCOM","TXN","MU","AMAT","KLAC","LRCX",
        "MRVL","ARM","MCHP","SWKS","QRVO","ONTO","ACLS","WOLF",
        # US REAL ESTATE + REIT
        "AMT","PLD","CCI","EQIX","DLR","O","WELL","VTR","SPG","PSA",
        # US EV + CLEAN ENERGY
        "TSLA","RIVN","LCID","NIO","XPEV","LI","CHPT","BLNK","EVGO",
        "ENPH","SEDG","RUN","FSLR","ARRY","SPWR",
        # GLOBAL ADR
        "TSM","ASML","NVO","BABA","JD","PDD","SONY","TM","SAP",
        "BIDU","NTES","SE","GRAB","GRAB","MELI","NU","GLOB",
    ]
    symbols = list(dict.fromkeys(symbols))   # the hand-written list repeats names; scan each symbol once

    from concurrent.futures import ThreadPoolExecutor, as_completed

    results = []

    def quick_scan(s):
        try:
            df = get_stock_data(s)
            if df is None or df.empty:
                return None
            df = prepare_features(df)
            if df is None or df.empty or len(df) < 60:
                return None
            latest = df.iloc[-1]
            # Quick filters only — no fundamentals, no FII, no breadth
            trend_score = int(latest.get("trend_score", 0))
            weinstein2  = bool(latest.get("weinstein_stage2", False))
            weekly_bull = bool(latest.get("weekly_bull_tide", False))
            adx         = float(latest.get("ADX", 25))
            rsi         = float(latest.get("RSI", 50))
            vcp         = bool(latest.get("vcp_setup", False))
            darvas      = bool(latest.get("darvas_breakout_up", False))
            livermore   = bool(latest.get("livermore_breakout", False))
            breakout52w = bool(latest.get("breakout_52w", False))
            ma20        = float(latest.get("MA20", 0))
            ma50        = float(latest.get("MA50", 0))
            stage4 = bool(latest.get("weinstein_stage4", False))
            stage3 = bool(latest.get("weinstein_stage3", False))
            if stage4 or stage3 or rsi > 78 or adx > 55:
                return None
            # Quick score
            score = 0
            if trend_score >= 7: score += 3
            if weinstein2:       score += 2
            if weekly_bull:      score += 2
            if adx < 40:         score += 1
            if vcp:              score += 2
            if darvas:           score += 2
            if livermore:        score += 1
            if breakout52w:      score += 3
            if ma20 > ma50:      score += 1
            if rsi < 70:         score += 1

            stage4 = bool(latest.get("weinstein_stage4", False))
            stage3 = bool(latest.get("weinstein_stage3", False))
            if stage4 or stage3 or rsi > 78 or adx > 55:
                return None
            
            if score >= 8:
                return {
                    "symbol":      s,
                    "score":       score,
                    "trend":       f"{trend_score}/9",
                    "stage2":      weinstein2,
                    "vcp":         vcp,
                    "darvas":      darvas,
                    "breakout52w": breakout52w,
                    "livermore":   livermore,
                    "rsi":         round(rsi, 1),
                    "adx":         round(adx, 1),
                }
        except:
            return None

    with ThreadPoolExecutor(max_workers=20) as executor:
        futures = {executor.submit(quick_scan, s): s for s in symbols}
        for future in as_completed(futures):
            result = future.result()
            if result:
                results.append(result)

    results.sort(key=lambda x: x["score"], reverse=True)

    return {
        "scan_time":   str(datetime.now()),
        "scanned":     len(symbols),
        "found":       len(results),
        "candidates":  results,
        "universe":    "NSE (India)" if all(x.endswith(".NS") for x in symbols) else "mixed",
        "note": "These are pre-filtered candidates. Search each in /predict for full analysis."
    }

@app.get("/paper-trades")
def get_paper_trades():
    return {"total_trades": len(paper_trades), "trades": paper_trades[-20:]}

@app.get("/paper-portfolio")
def paper_portfolio():
    return {"paper_balance": round(paper_balance,2),
            "open_positions": len(open_positions), "positions": open_positions[-10:]}

@app.get("/expectancy")
def get_expectancy(symbol: str = "AAPL"):
    symbol = normalize_symbol(symbol)
    """
    Van Tharp — R-Multiple and Expectancy Calculator
    Shows real edge of the system on this stock
    """
    df = get_stock_data(symbol)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.loc[:, ~df.columns.duplicated()]
    if df.empty: return JSONResponse(status_code=404, content={"error": "No price data for symbol (invalid, delisted or provider unavailable)"})
    df = prepare_features(df)
    if len(df) < 100: return JSONResponse(status_code=422, content={"error": "Not enough data"})

    r_multiples = []
    wins = losses = 0

    for i in range(50, len(df) - 6):
        row     = df.iloc[i]
        price   = float(row["Close"])
        atr     = float(row["ATR"]) if "ATR" in row else price * 0.02

        # Entry and stops using ATR
        stop_loss = price - 1.5 * atr
        target    = price + 2.0 * atr
        risk_1r   = price - stop_loss   # 1R in price terms

        if risk_1r <= 0: continue

        # Check what actually happened over next 5 days
        future_prices = [float(df.iloc[i+j]["Close"]) for j in range(1, 6)]
        max_gain = max(future_prices) - price
        max_loss = min(future_prices) - price

        # Did it hit target or stop first?
        hit_target = max_gain >= (target - price)
        hit_stop   = max_loss  <= (stop_loss - price)

        if hit_target and not hit_stop:
            r = (target - price) / risk_1r  # positive R
            wins += 1
        elif hit_stop:
            r = (stop_loss - price) / risk_1r  # negative R (between -1 and -2)
            losses += 1
        else:
            # Neither hit — use actual 5-day return
            r = (future_prices[-1] - price) / risk_1r
            if r > 0: wins += 1
            else:     losses += 1

        r_multiples.append(round(r, 3))

    if not r_multiples:
        return JSONResponse(status_code=422, content={"error": "Not enough trades"})

    total      = len(r_multiples)
    avg_r      = sum(r_multiples) / total
    std_r      = float(np.std(r_multiples))
    win_r      = [r for r in r_multiples if r > 0]
    loss_r     = [r for r in r_multiples if r <= 0]
    avg_win_r  = sum(win_r) / len(win_r)   if win_r  else 0
    avg_loss_r = sum(loss_r)/ len(loss_r)  if loss_r else 0
    win_rate   = wins / total * 100

    # SQN — System Quality Number (Tharp)
    # > 2.0 good, > 3.0 excellent, > 5.0 superb
    sqn = round((avg_r / std_r) * (total ** 0.5), 2) if std_r > 0 else 0

    # Expectancy
    expectancy = round(avg_r, 3)

    # Profit factor
    gross_wins   = sum(r for r in r_multiples if r > 0)
    gross_losses = abs(sum(r for r in r_multiples if r <= 0))
    profit_factor = round(gross_wins / gross_losses, 2) if gross_losses > 0 else None   # undefined without losses; never an invented number

    # Market type for this stock
    latest_vol = float(df["realized_vol_20"].iloc[-1]) if "realized_vol_20" in df.columns else 0
    avg_vol    = float(df["realized_vol_20"].rolling(60).mean().iloc[-1]) if "realized_vol_20" in df.columns else 0
    ma20       = float(df["MA20"].iloc[-1])
    ma50       = float(df["MA50"].iloc[-1])

    if ma20 > ma50:
        trend = "BULL"
    elif ma20 < ma50:
        trend = "BEAR"
    else:
        trend = "SIDEWAYS"

    if latest_vol > avg_vol * 1.3:
        vol_type = "VOLATILE"
    else:
        vol_type = "QUIET"

    market_type = f"{vol_type}_{trend}"

    # Recommended position sizing
    if sqn >= 3.0:
        recommended_risk = "2.0% per trade (system is excellent)"
    elif sqn >= 2.0:
        recommended_risk = "1.5% per trade (system is good)"
    elif sqn >= 1.0:
        recommended_risk = "1.0% per trade (system is marginal)"
    else:
        recommended_risk = "0.5% or stop trading (system not working in current market)"

    return {
        "symbol":          symbol,
        "total_trades":    total,
        "win_rate":        round(win_rate, 2),
        "expectancy_r":    expectancy,
        "expectancy_note": f"On average make {expectancy:.2f}R per trade",
        "avg_win_r":       round(avg_win_r, 2),
        "avg_loss_r":      round(avg_loss_r, 2),
        "profit_factor":   profit_factor,
        "sqn":             sqn,
        "sqn_rating":      "SUPERB" if sqn > 5 else "EXCELLENT" if sqn > 3 else "GOOD" if sqn > 2 else "MARGINAL" if sqn > 1 else "POOR",
        "market_type":     market_type,
        "recommended_risk_pct": recommended_risk,
        "r_distribution": {
            "best_trade":  round(max(r_multiples), 2),
            "worst_trade": round(min(r_multiples), 2),
            "avg":         round(avg_r, 3),
            "std_dev":     round(std_r, 3),
        },
        "tharp_insight": f"Win rate {win_rate:.0f}% with {avg_win_r:.1f}R avg win vs {avg_loss_r:.1f}R avg loss = {'positive' if expectancy > 0 else 'NEGATIVE'} expectancy"
    }

def update_model_performance(symbol, last_preds, next_price):
    global model_performance, model_weights
    actual = 1 if next_price > last_preds["price"] else 0
    for model in ["dt", "rf", "lr", "xgb"]:
        pred = last_preds[model]
        model_performance[model].append(1 if pred == actual else 0)
        model_performance[model] = model_performance[model][-50:]
    scores = {m: sum(model_performance[m])/len(model_performance[m])
              if model_performance[m] else 0.25 for m in model_performance}
    total = sum(scores.values())
    if total > 0:
        model_weights = {m: scores[m]/total for m in scores}

@app.get("/should-trade")
def should_trade(symbol: str = Query(...)):
    symbol = normalize_symbol(symbol)
    try:
        df = get_stock_data(symbol)
        if df is None or df.empty:
            return {"should_trade": False, "reason": "No data"}
        df = prepare_features(df)
        if df is None or len(df) < 200:
            return {"should_trade": False, "reason": "Not enough history"}
        
        train_end = int(len(df) * 0.7)
        test_df = df.iloc[train_end:].copy()
        
        wins = losses = 0
        total_profit = total_loss = 0
        signals_fired = 0
        
        for i in range(len(test_df) - 10):
            row = test_df.iloc[i]
            
            # Apply buy logic — need 4+ confirmations
            trend_score = int(row.get("trend_score", 0))
            weinstein2 = bool(row.get("weinstein_stage2", False))
            adx = float(row.get("ADX", 25))
            rsi = float(row.get("RSI", 50))
            adx_rising = bool(row.get("ADX_rising", False))
            vol_breakout = float(row.get("vol_ratio", 1)) > 1.5
            vcp = bool(row.get("vcp_setup", False))
            darvas = bool(row.get("darvas_breakout_up", False))
            breakout52 = bool(row.get("breakout_52w", False))
            
            confirmations = 0
            if weinstein2 and trend_score >= 7: confirmations += 1
            if vol_breakout: confirmations += 1
            if 20 < adx < 40 and adx_rising and 40 < rsi < 65: confirmations += 1
            if vcp or darvas or breakout52: confirmations += 1
            if trend_score >= 8: confirmations += 1
            
            if confirmations < 2:
                continue  # No trade
            
            signals_fired += 1
            entry = float(row["Close"])
            atr_val = float(row.get("ATR", entry * 0.02))
            stop = entry - (2.0 * atr_val)
            target = entry + (2.5 * (entry - stop))
            
            for j in range(1, 11):
                if i + j >= len(test_df): break
                future_low = float(test_df.iloc[i+j]["Low"])
                future_high = float(test_df.iloc[i+j]["High"])
                if future_low <= stop:
                    losses += 1
                    total_loss += (entry - stop)
                    break
                elif future_high >= target:
                    wins += 1
                    total_profit += (target - entry)
                    break
        
        total_trades = wins + losses
        if total_trades < 5:
            return {
                "should_trade": False,
                "symbol": symbol,
                "reason": f"Too few signals ({total_trades} trades, {signals_fired} fired)",
                "signals_fired": signals_fired
            }
        
        win_rate = (wins / total_trades) * 100
        profit_factor = (total_profit / total_loss) if total_loss > 0 else None   # undefined without losses
        if profit_factor is None:
            edge_exists = False
            reason = f"No losing trades in {total_trades} — profit factor undefined; sample too small to judge an edge"
        else:
            edge_exists = profit_factor >= 1.1 and win_rate >= 35
            reason = "Has edge ✅" if edge_exists else f"Weak edge (PF: {profit_factor:.2f}, WR: {win_rate:.0f}%)"

        return {
            "should_trade": edge_exists,
            "symbol": symbol,
            "win_rate": round(win_rate, 2),
            "profit_factor": None if profit_factor is None else round(profit_factor, 2),
            "total_trades": total_trades,
            "signals_fired": signals_fired,
            "reason": reason,
        }
    except Exception as e:
        log.warning("should-trade failed for %s: %s", symbol, type(e).__name__)
        return JSONResponse(status_code=500, content={"should_trade": False, "reason": "Analysis failed"})
