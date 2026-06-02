import joblib
import numpy as np
import random
import pandas as pd
import requests
import csv
import os
import yfinance as yf
from datetime import datetime, timedelta
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from data import get_stock_data, get_stock_info
from ai import analyze_stock_ai
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
import shap

print("STOCKSIGNAL v3 — DAVEY + O'NEIL + ALDRIDGE EDITION")

dt_model = None; rf_model = None; lr_model = None; xgb_model = None; gb_model = None
scaler = None; explainer = None

model_weights = {"dt": 0.20, "rf": 0.20, "lr": 0.20, "xgb": 0.20, "gb": 0.20}
model_performance = {"dt": [], "rf": [], "lr": [], "xgb": []}
last_trade_time = None
paper_trades = []; paper_balance = 100000; open_positions = []
position_tracker = {}
# Cache fundamentals — prevents yfinance rate limiting
_fundamental_cache = {}
_cache_timestamp   = {}
CACHE_TTL          = 3600  # 1 hour

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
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
        delv_pct = float(data.get("marketDeptOrderBook", {}).get("tradeInfo", {}).get("deliveryToTradedQuantity", 0))
        return {
            "delivery_pct":    delv_pct,
            "delivery_high":   delv_pct > 60,   # 60%+ delivery = real buying
            "delivery_low":    delv_pct < 20,   # below 20% = speculation only
        }
    except:
        return {"delivery_pct": 0, "delivery_high": False, "delivery_low": False}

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
        pcr = round(pe_oi / ce_oi, 2) if ce_oi > 0 else 1.0
        return {
            "pcr":          pcr,
            "pcr_bullish":  pcr > 1.2,   # too many puts = contrarian buy
            "pcr_bearish":  pcr < 0.7,   # too many calls = complacency
            "pcr_neutral":  0.7 <= pcr <= 1.2,
            "total_ce_oi":  ce_oi,
            "total_pe_oi":  pe_oi,
        }
    except:
        return {
            "pcr": 1.0, "pcr_bullish": False,
            "pcr_bearish": False, "pcr_neutral": True,
            "total_ce_oi": 0, "total_pe_oi": 0,
        }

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
    except:
        return {
            "fii_net_today": 0, "fii_net_5d": 0,
            "dii_net_today": 0, "dii_net_5d": 0,
            "fii_buying_streak": 0, "fii_selling_streak": 0,
        }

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
    df["pivot_high"] = df["High"].where(
        (df["High"] > df["High"].shift(1)) &
        (df["High"] > df["High"].shift(2)) &
        (df["High"] > df["High"].shift(-1)) &
        (df["High"] > df["High"].shift(-2)),
        np.nan
    )
    df["pivot_low"] = df["Low"].where(
        (df["Low"] < df["Low"].shift(1)) &
        (df["Low"] < df["Low"].shift(2)) &
        (df["Low"] < df["Low"].shift(-1)) &
        (df["Low"] < df["Low"].shift(-2)),
        np.nan
    )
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

    df.dropna(subset=["RSI","MA20","MA50","ATR","ADX","BB_pos","MFI","stoch_k","zscore"], inplace=True)
    df = df.copy()  # defragment
    return df

@app.on_event("startup")
def load_models():
    global dt_model, rf_model, lr_model, xgb_model, gb_model, scaler, explainer
    try:
        import os
        base = os.path.dirname(os.path.abspath(__file__))
        dt_model  = joblib.load(os.path.join(base, "dt.pkl"))
        rf_model  = joblib.load(os.path.join(base, "rf.pkl"))
        lr_model  = joblib.load(os.path.join(base, "lr.pkl"))
        xgb_model = joblib.load(os.path.join(base, "xgb.pkl"))
        scaler    = joblib.load(os.path.join(base, "scaler.pkl"))
        explainer = joblib.load(os.path.join(base, "explainer.pkl"))
        try:
            gb_model = joblib.load(os.path.join(base, "gb.pkl"))
        except:
            gb_model = None
        # Load feature cols to verify alignment
        saved_cols = joblib.load(os.path.join(base, "feature_cols.pkl"))
        print(f"✅ Models loaded — {len(saved_cols)} features: {saved_cols}")
    except Exception as e:
        print(f"❌ Model load failed: {e}")
        _train_from_scratch()

def _train_from_scratch():
    global dt_model, rf_model, lr_model, xgb_model, scaler, explainer
    symbols = [
        "AAPL","TSLA","MSFT","GOOGL","AMZN",
        "JPM","GS","BAC","MS",
        "UBER","DIS","PYPL","CRM","ADBE",
        "RELIANCE.NS","TCS.NS","INFY.NS","HDFCBANK.NS","ICICIBANK.NS"
    ]
    all_data = []
    for s in symbols:
        try:
            df = get_stock_data(s)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df = df.loc[:, ~df.columns.duplicated()]
            df = prepare_features(df)
            if not df.empty:
                all_data.append(df)
        except Exception as e:
            print(f"Skipped {s}: {e}")
    if not all_data:
        print("No training data"); return
    df = pd.concat(all_data, ignore_index=True)
    df["Close"] = df["Close"].astype(float)
    df["target"] = (df["Close"].shift(-1) > df["Close"]).astype(int)
    df.dropna(subset=["target"], inplace=True)
    feature_cols = ["RSI","MA20","MA50","momentum","volatility",
                    "ATR","ADX","BB_pos","vol_ratio","zscore",
                    "trend_score","MFI","stoch_k"]
    # Only use cols that exist
    feature_cols = [c for c in feature_cols if c in df.columns]
    X = df[feature_cols]
    y = df["target"]
    scaler    = StandardScaler()
    X_scaled  = scaler.fit_transform(X)
    X_scaled  = X_scaled[:-1]; y = y[:-1]
    dt_model  = DecisionTreeClassifier(max_depth=5, random_state=42)
    rf_model  = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
    lr_model  = LogisticRegression(max_iter=1000, random_state=42)
    xgb_model = XGBClassifier(n_estimators=100, max_depth=5, learning_rate=0.1,
                               subsample=0.8, colsample_bytree=0.8,
                               eval_metric="logloss", random_state=42, verbosity=0)
    for m in [dt_model, rf_model, lr_model, xgb_model]:
        m.fit(X_scaled, y)
    explainer = shap.TreeExplainer(xgb_model)
    import os, pickle
    base = os.path.dirname(os.path.abspath(__file__))
    joblib.dump(dt_model,  os.path.join(base, "dt.pkl"))
    joblib.dump(rf_model,  os.path.join(base, "rf.pkl"))
    joblib.dump(lr_model,  os.path.join(base, "lr.pkl"))
    joblib.dump(xgb_model, os.path.join(base, "xgb.pkl"))
    joblib.dump(scaler,    os.path.join(base, "scaler.pkl"))
    joblib.dump(explainer, os.path.join(base, "explainer.pkl"))
    joblib.dump(["RSI","MA20","MA50","momentum","volatility","ATR","ADX","BB_pos","vol_ratio","zscore","trend_score","MFI","stoch_k"], os.path.join(base, "feature_cols.pkl"))
    print("✅ Models trained and saved")
    print("✅ Models trained and saved")

@app.get("/health")
def health():
    return {
        "status": "ok",
        "models_ready": dt_model is not None,
        "models_loaded": {
            "dt":  dt_model  is not None,
            "rf":  rf_model  is not None,
            "lr":  lr_model  is not None,
            "xgb": xgb_model is not None,
            "gb":  gb_model  is not None,
        },
        "version": "v4 — 13 filters + 8 books + 300 stocks",
        "features": 16,
        "symbols_in_scan": 150,
    }

@app.get("/search")
def search_stock(query: str):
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
    return [s for s in data if query.lower() in s["symbol"].lower() or query.lower() in s["name"].lower()]


@app.get("/predict")
def predict(symbol: str = Query("AAPL"), track: bool = Query(True)):
    global last_trade_time, paper_trades, open_positions, position_tracker

    breadth_pct = 50; breadth_bull = True
    breadth_mixed = False; breadth_bear = False
    rates_falling = False; rates_rising = False 
    mkt_stage2 = True; mkt_stage4 = False; mkt_return = 0
    fii_net_today = 0; fii_net_5d = 0; dii_net_5d = 0
    fii_buying = True; fii_selling = False
    fii_strong_buy = False; dii_supporting = False; fii_buying_days = 0
    delivery_pct = 0; delivery_high = False; delivery_low = False
    pcr = 1.0; pcr_bullish = False; pcr_bearish = False
    sector_uptrend = True; sector_downtrend = False
    sec_momentum = 0; sector_strong = False; sector_weak = False
    rs_vs_index = 0; rs_leader = False; rs_laggard = False; rs_rating = 0


    # ── Sentiment ──────────────────────────────────────────────────────
    try:
        res = requests.get(f"https://stocksignal-sentiment.onrender.com/sentiment?symbol={symbol}", timeout=5)
        sentiment_score      = res.json().get("score", 0)
        sentiment_score_norm = round((sentiment_score + 1) * 50, 2)
    except:
        # Fallback: run sentiment inline if service not running
        try:
            import yfinance as yf
            _news = yf.Ticker(symbol).news or []
            _bull = ["surge","soar","rally","jump","gain","beat","strong","growth","profit","upgrade","buy","record"]
            _bear = ["fall","drop","plunge","crash","loss","weak","miss","decline","cut","downgrade","sell","warn"]
            _scores = []
            for _a in _news[:10]:
                _t = (_a.get("title","") + " " + (_a.get("summary","") or "")).lower()
                _b = sum(1 for w in _bull if w in _t)
                _br = sum(1 for w in _bear if w in _t)
                _tot = _b + _br
                _scores.append((_b - _br) / _tot if _tot > 0 else 0)
            sentiment_score = round(sum(_scores)/len(_scores), 3) if _scores else 0
            sentiment_score_norm = round((sentiment_score + 1) * 50, 2)
        except:
            sentiment_score = 0; sentiment_score_norm = 50

    # ── VIX Fear Gauge ─────────────────────────────────────────────────
    try:
        vix_df  = yf.download("^VIX", period="5d", progress=False)
        if isinstance(vix_df.columns, pd.MultiIndex):
            vix_df.columns = vix_df.columns.get_level_values(0)
        vix     = float(vix_df["Close"].iloc[-1]) if not vix_df.empty else 20
    except:
        vix = 20

    if ".NS" in symbol:
        try:
            ivix_df = yf.download("^INDIAVIX", period="5d", progress=False)
            if isinstance(ivix_df.columns, pd.MultiIndex):
                ivix_df.columns = ivix_df.columns.get_level_values(0)
            vix = float(ivix_df["Close"].iloc[-1]) if not ivix_df.empty else vix
        except:
            pass

    vix_extreme_fear  = vix > 35
    vix_high_fear     = vix > 25
    vix_neutral       = 15 <= vix <= 25
    vix_complacency   = vix < 15


    # ── Data ───────────────────────────────────────────────────────────
    df = get_stock_data(symbol)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.loc[:, ~df.columns.duplicated()]
    # yfinance sometimes returns Price instead of Close
    if "Close" not in df.columns and "Price" in df.columns:
        df["Close"] = df["Price"]
    if "Close" not in df.columns:
        return {"error": "Invalid symbol"}
    df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
    df.dropna(inplace=True)
    if df.empty: return {"error": "Invalid symbol"}

    df = prepare_features(df)
    if df is None or df.empty or len(df) < 60:
        return {"error": "Not enough data"}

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

    # ── VIX Fear Gauge ─────────────────────────────────────────────────
    try:
        vix_df = yf.download("^VIX", period="5d", progress=False)
        if isinstance(vix_df.columns, pd.MultiIndex):
            vix_df.columns = vix_df.columns.get_level_values(0)
        vix = float(vix_df["Close"].iloc[-1]) if not vix_df.empty else 20
    except:
        vix = 20

    if ".NS" in symbol:
        try:
            ivix_df = yf.download("^INDIAVIX", period="5d", progress=False)
            if isinstance(ivix_df.columns, pd.MultiIndex):
                ivix_df.columns = ivix_df.columns.get_level_values(0)
            vix = float(ivix_df["Close"].iloc[-1]) if not ivix_df.empty else vix
        except:
            pass

    vix_extreme_fear = vix > 35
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
    vix_high_fear    = vix > 25
    vix_neutral      = 15 <= vix <= 25
    vix_complacency  = vix < 15
    vol_breakout       = bool(latest.get("vol_breakout", False))
    adx_rising         = bool(latest.get("ADX_rising", True))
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

    # ── O'Neil indicators ──────────────────────────────────────────────
    is_leader          = bool(latest.get("is_leader", False))
    # ── Minervini Trend Template ──────────────────────────────────────
    trend_template   = bool(latest.get("trend_template", False))
    trend_score      = int(latest.get("trend_score", 0))
    tt1 = bool(latest.get("tt1", False))
    tt2 = bool(latest.get("tt2", False))
    tt3 = bool(latest.get("tt3", False))
    tt4 = bool(latest.get("tt4", False))
    tt5 = bool(latest.get("tt5", False))
    tt6 = bool(latest.get("tt6", False))
    tt7 = bool(latest.get("tt7", False))
    tt8 = bool(latest.get("tt8", False))
    tt9 = bool(latest.get("tt9", False))

    # ── Weinstein Stage ───────────────────────────────────────────────
    weinstein_stage2 = bool(latest.get("weinstein_stage2", False))
    weinstein_stage4 = bool(latest.get("weinstein_stage4", False))

    # ── VCP ───────────────────────────────────────────────────────────
    vcp_setup        = bool(latest.get("vcp_setup", False))
    vcp_contracting  = bool(latest.get("vcp_contracting", False))
    vol_dry          = bool(latest.get("vol_dry", False))

    # ── MA values ─────────────────────────────────────────────────────
    ma150 = float(latest.get("MA150", ma50))
    ma200 = float(latest.get("MA200", ma50))
    accum_days         = float(latest.get("accum_days", 10))
    distrib_days       = float(latest.get("distrib_days", 10))
    institutional_buying = bool(latest.get("institutional_buying", False))
    distribution_warning = distrib_days >= 5
    distrib_count      = float(latest.get("distrib_count_25d", 0))
    follow_through     = bool(latest.get("follow_through", False))
    market_top_warning = distrib_count >= 5
    near_52w_high      = bool(latest.get("near_52w_high", True))
    pct_from_52w       = float(latest.get("pct_from_52w_high", -10))

    # ── O'Neil CANSLIM — C: Current Quarterly Earnings ────────────────
    # ════════════════════════════════════════════════════════════════
    # PETER LYNCH — One Up on Wall Street
    # Fundamental quality checks before any trade
    # These run BEFORE O'Neil checks — bad fundamentals = no trade
    # ════════════════════════════════════════════════════════════════
    # Check cache first
    import time
    now = time.time()
    if symbol in _fundamental_cache and (now - _cache_timestamp.get(symbol, 0)) < CACHE_TTL:
        lynch_info = _fundamental_cache[symbol]
    else:
        try:
            lynch_ticker = yf.Ticker(symbol)
            lynch_info   = lynch_ticker.info or {}
            if lynch_info:
                _fundamental_cache[symbol] = lynch_info
                _cache_timestamp[symbol]   = now
        except:
            lynch_info = {}

    try:
        pe_ratio      = float(lynch_info.get("trailingPE", 0) or 0)
        growth_rate   = float(lynch_info.get("earningsGrowth", 0) or 0) * 100
        if pe_ratio > 0 and growth_rate > 0:
            peg_ratio = pe_ratio / growth_rate
        else:
            peg_ratio = 999

        peg_undervalued = 0 < peg_ratio < 1.0
        peg_fair        = 1.0 <= peg_ratio <= 2.0
        peg_overvalued  = peg_ratio > 2.0

        # ── Debt to Equity (Lynch: low debt = can't go bankrupt) ──
        # Below 0.3 = fortress balance sheet
        # 0.3-0.8   = acceptable
        # Above 1.0 = risky, avoid
        # Above 2.0 = danger zone regardless of signals
        debt_to_equity = float(lynch_info.get("debtToEquity", 0) or 0) / 100
        debt_safe      = debt_to_equity < 0.5
        debt_risky     = debt_to_equity > 1.0
        debt_danger    = debt_to_equity > 2.0

        # ── Cash Per Share (Lynch: hidden value) ──────────────────
        # If cash per share > 30% of stock price = massive margin of safety
        # You're buying the business at a big discount
        total_cash     = float(lynch_info.get("totalCash", 0) or 0)
        shares_out     = float(lynch_info.get("sharesOutstanding", 1) or 1)
        cash_per_share = total_cash / shares_out if shares_out > 0 else 0
        cash_rich      = cash_per_share > (price * 0.3)  # 30%+ cash = very safe

        # ── Share Buyback Signal (Lynch: management confidence) ────
        # Company buying back its own shares = management thinks stock is cheap
        # Shares outstanding shrinking = EPS automatically increases
        # This is Lynch's "purest synergy" — better than acquisitions
        shares_float   = float(lynch_info.get("floatShares", 0) or 0)
        shares_total   = float(lynch_info.get("sharesOutstanding", 0) or 0)
        buyback_signal = (shares_float > 0 and shares_total > 0 and
                         shares_float < shares_total * 0.95)  # float shrinking

        # ── Lynch Stock Category (based on revenue growth) ────────
        # Determines which Lynch category this stock falls into
        # Fast Growers = 20-50% revenue growth = Lynch's sweet spot
        # Stalwarts = 8-20% = good but less exciting
        # Slow Growers = below 8% = avoid for swing trading
        revenue_growth = float(lynch_info.get("revenueGrowth", 0) or 0) * 100
        if revenue_growth >= 25:
            lynch_category = "FAST_GROWER"    # Lynch's primary target
        elif revenue_growth >= 10:
            lynch_category = "STALWART"       # Solid, buy at low PE
        elif revenue_growth >= 0:
            lynch_category = "SLOW_GROWER"    # Avoid for swing trading
        else:
            lynch_category = "DECLINING"      # Never buy

        # ── Profit Margin trend (Lynch: expanding margins = power) ─
        # Company that can raise prices without losing customers = moat
        # Gross margins expanding = pricing power = durable business
        profit_margin  = float(lynch_info.get("profitMargins", 0) or 0) * 100
        margin_healthy = profit_margin > 10   # 10%+ net margin = solid
        margin_strong  = profit_margin > 20   # 20%+ = exceptional

        # ── Insider Ownership (Lynch: skin in the game) ────────────
        # High insider ownership = management aligned with shareholders
        # Above 20% = good alignment
        # Above 50% = exceptional (common in Indian promoter-owned companies)
        insider_pct    = float(lynch_info.get("heldPercentInsiders", 0) or 0) * 100
        insider_aligned = insider_pct > 20
        insider_strong  = insider_pct > 50   # promoter-style ownership

    except Exception as e:
        # If fundamentals fail to load, use neutral defaults
        # Don't block trade — just don't add fundamental bonus
        peg_ratio       = 999
        peg_undervalued = False
        peg_fair        = True
        peg_overvalued  = False
        debt_to_equity  = 0.3
        debt_safe       = True
        debt_risky      = False
        debt_danger     = False
        cash_per_share  = 0
        cash_rich       = False
        buyback_signal  = False
        lynch_category  = "UNKNOWN"
        revenue_growth  = 0
        profit_margin   = 0
        margin_healthy  = False
        margin_strong   = False
        insider_pct     = 0
        insider_aligned = False
        insider_strong  = False

    try:
        ticker = yf.Ticker(symbol)
        income = ticker.quarterly_financials
        if income is not None and not income.empty and "Net Income" in income.index:
            net_income = income.loc["Net Income"].dropna()
            if len(net_income) >= 5:
                q_latest    = float(net_income.iloc[0])
                q_year_ago  = float(net_income.iloc[4])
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

    # ── Earnings Surprise Momentum ────────────────────────────────────
    # When stock beats earnings by 20%+ — tends to keep going 4-8 weeks
    # Post-earnings drift = most proven anomaly in markets
    try:
        earn_hist = yf.Ticker(symbol).earnings_history
        if earn_hist is not None and not earn_hist.empty:
            latest_earn = earn_hist.iloc[0]
            est   = float(latest_earn.get("epsEstimate", 0) or 0)
            actual_eps = float(latest_earn.get("epsActual", 0) or 0)
            if est != 0:
                surprise_pct = ((actual_eps - est) / abs(est)) * 100
                earnings_beat_big  = surprise_pct > 20   # beat by 20%+
                earnings_miss_big  = surprise_pct < -20  # missed by 20%+
            else:
                surprise_pct = 0; earnings_beat_big = False; earnings_miss_big = False
        else:
            surprise_pct = 0; earnings_beat_big = False; earnings_miss_big = False
    except:
        surprise_pct = 0; earnings_beat_big = False; earnings_miss_big = False

    # ── O'Neil CANSLIM — A: Annual Earnings + ROE ─────────────────────

    # ── Lynch Inventory Warning ────────────────────────────────────────
    # Lynch's early warning signal: if inventory grows faster than sales
    # the company can't sell what it's making = trouble ahead
    # This appears in financials BEFORE earnings disappoint
    # One of the most reliable pre-crash signals in consumer/retail stocks

    # ════════════════════════════════════════════════════════════════
    # PHILIP FISHER — Common Stocks and Uncommon Profits
    # Quality filters — find truly outstanding businesses
    # ════════════════════════════════════════════════════════════════
    try:
        # R&D Investment — Fisher Point 2 & 3
        # Companies spending 8%+ revenue on R&D = building future moats
        rd_expense   = float(lynch_info.get("researchDevelopment", 0) or 0)
        total_rev    = float(lynch_info.get("totalRevenue", 1) or 1)
        rd_ratio     = (rd_expense / total_rev * 100) if total_rev > 0 else 0
        rd_investing = rd_ratio > 5    # 5%+ R&D = investing in future
        rd_heavy     = rd_ratio > 10   # 10%+ = serious moat building

        # Revenue per Employee — Fisher Point 4 (sales efficiency)
        employees      = float(lynch_info.get("fullTimeEmployees", 1) or 1)
        rev_per_emp    = (total_rev / employees) if employees > 0 else 0
        # Normalize — above $500k per employee = efficient
        efficient_sales = rev_per_emp > 500_000

        # Operating Cash Flow Quality — Fisher Point 10
        # If OCF > Net Income consistently = real earnings, not accounting tricks
        op_cashflow  = float(lynch_info.get("operatingCashflow", 0) or 0)
        net_income   = float(lynch_info.get("netIncomeToCommon", 1) or 1)
        cashflow_quality = (op_cashflow > net_income * 0.8) if net_income > 0 else False
        cashflow_danger  = (op_cashflow < net_income * 0.3) if net_income > 0 else False

        # Capex Investment — Fisher Point 12 (long-range thinking)
        capex        = abs(float(lynch_info.get("capitalExpenditures", 0) or 0))
        capex_ratio  = (capex / total_rev * 100) if total_rev > 0 else 0
        investing_future = capex_ratio > 3   # 3%+ capex = investing in growth

        # Free Cash Flow — Fisher Point 13 (can fund growth internally)
        free_cashflow    = op_cashflow - capex
        fcf_positive     = free_cashflow > 0
        fcf_strong       = free_cashflow > net_income * 0.8 if net_income > 0 else False

        # Fisher Scuttlebutt Score (0-6) — composite quality score
        fisher_score = sum([
            rd_investing,        # investing in future
            efficient_sales,     # sales efficiency
            cashflow_quality,    # real earnings
            investing_future,    # capex signal
            fcf_positive,        # generates cash
            margin_healthy,      # from Lynch block above
        ])
        fisher_outstanding = fisher_score >= 5  # 5+/6 = outstanding business
        fisher_good        = fisher_score >= 3  # 3+/6 = good business
        fisher_weak        = fisher_score <= 1  # 1-/6 = weak business

    except:
        rd_ratio          = 0
        rd_investing      = False
        rd_heavy          = False
        efficient_sales   = False
        cashflow_quality  = False
        cashflow_danger   = False
        capex_ratio       = 0
        investing_future  = False
        free_cashflow     = 0
        fcf_positive      = False
        fcf_strong        = False
        fisher_score      = 0
        fisher_outstanding = False
        fisher_good       = False
        fisher_weak       = False

    try:
        bs          = lynch_ticker.quarterly_balance_sheet
        rev         = lynch_ticker.quarterly_financials
        inventory_warning = False
        if (bs is not None and not bs.empty and
            rev is not None and not rev.empty and
            "Inventory" in bs.index and
            "Total Revenue" in rev.index):
            inv  = bs.loc["Inventory"].dropna()
            revs = rev.loc["Total Revenue"].dropna()
            if len(inv) >= 2 and len(revs) >= 2:
                inv_growth  = (float(inv.iloc[0]) - float(inv.iloc[1])) / abs(float(inv.iloc[1])) * 100 if float(inv.iloc[1]) != 0 else 0
                rev_growth2 = (float(revs.iloc[0]) - float(revs.iloc[1])) / abs(float(revs.iloc[1])) * 100 if float(revs.iloc[1]) != 0 else 0
                # Inventory growing 20%+ faster than revenue = warning
                inventory_warning = inv_growth > (rev_growth2 + 20)
    except:
        inventory_warning = False
    try:
        annual = ticker.financials
        if annual is not None and not annual.empty and "Net Income" in annual.index:
            net_annual = annual.loc["Net Income"].dropna()
            if len(net_annual) >= 3:
                y0 = float(net_annual.iloc[0])
                y1 = float(net_annual.iloc[1])
                y2 = float(net_annual.iloc[2])
                annual_growth_ok   = (y0 > y1 > y2) and y0 > 0
                annual_growth_rate = ((y0 - y2) / abs(y2) * 50) if y2 != 0 else 0
            else:
                annual_growth_ok = False; annual_growth_rate = 0
        else:
            annual_growth_ok = False; annual_growth_rate = 0
        roe        = float(ticker.info.get("returnOnEquity", 0) or 0) * 100
        roe_strong = roe > 17
    except:
        annual_growth_ok = False; annual_growth_rate = 0
        roe = 0; roe_strong = False

    # ── ADX zones ─────────────────────────────────────────────────────
    adx_flat      = adx < 20
    adx_trending  = 20 <= adx <= 35
    adx_exhausted = adx > 40

    liquid = vol_ratio >= 0.5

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
        highest_10       = float(df["High"].iloc[-11:-1].max())
        lowest_10        = float(df["Low"].iloc[-11:-1].min())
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

    # ── Timed Exit + Profit Tracker — Davey Exit #3 + #8 + #11 ───────
    tracker      = position_tracker.get(symbol, {})
    bars_held    = tracker.get("bars_held", 0)
    entry_price  = tracker.get("entry_price", price)
    peak_profit  = tracker.get("peak_profit", 0.0)
    direction    = tracker.get("direction", "")

    # ── O'Neil 20-25% Profit Take Rule ───────────────────────────────
    profit_pct           = ((price - entry_price) / entry_price * 100) if entry_price > 0 and direction == "BUY" else 0
    oneil_profit_target  = profit_pct >= 20
    oneil_hold_exception = profit_pct >= 20 and bars_held <= 3
    direction    = tracker.get("direction", "")

    current_profit = (price - entry_price) if direction == "BUY" else (entry_price - price) if direction == "SELL" else 0.0
    if current_profit > peak_profit:
        peak_profit = current_profit
        if symbol in position_tracker:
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
    feat_cols = [c for c in feat_cols if c in latest.index]
    feat_df   = pd.DataFrame([latest[feat_cols]])
    features  = scaler.transform(feat_df)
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

    shap_values = explainer.shap_values(features)[0]
    shap_sorted = dict(sorted({feat_cols[i]: float(shap_values[i]) for i in range(len(feat_cols))}.items(),
                               key=lambda x: abs(x[1]), reverse=True))
    votes     = dt_pred + rf_pred + lr_pred + xgb_pred + (gb_pred if gb_model else 0)
    total_models = 5 if gb_model else 4
    agreement = f"{votes}/{total_models} models bullish"

    # ── A+ Setup Score — only trade the best setups ───────────────────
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

    # Basic
    if ma20 > ma50: signals.append("MA20 > MA50 (Bullish)"); score += 1
    else:           signals.append("MA20 < MA50 (Bearish)"); score -= 1
    if rsi < 30:    signals.append("RSI Oversold"); score += 2
    elif rsi > 70:  signals.append("RSI Overbought"); score -= 2
    else:           signals.append("RSI Neutral")
    if momentum > 0: signals.append("Momentum Positive"); score += 1
    else:            signals.append("Momentum Negative"); score -= 1

    # Davey signals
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

    # O'Neil signals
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
    # Minervini Trend Template signals
    if trend_template:
        signals.append(f"✅ Minervini Trend Template — ALL 8 CONDITIONS MET [{trend_score}/9]"); score += 4
    elif trend_score >= 6:
        signals.append(f"Trend Template Partial — {trend_score}/9 conditions [Minervini]"); score += 2
    elif trend_score >= 4:
        signals.append(f"Trend Template Weak — {trend_score}/9 conditions [Minervini]"); score += 0
    else:
        signals.append(f"❌ Trend Template FAILED — {trend_score}/9 [Minervini] — Avoid"); score -= 3

    # Weinstein Stage
    if weinstein_stage2:
        signals.append("Stage 2 Uptrend — Weinstein Confirmed"); score += 2
    if weinstein_stage4:
        signals.append("⛔ Stage 4 Decline — Weinstein — Never Buy"); score -= 4

    # VCP
    if vcp_setup:
        signals.append("VCP Setup — Volatility Contracting + Volume Drying [Minervini]"); score += 3
    elif vcp_contracting:
        signals.append("Range Contracting — Partial VCP [Minervini]"); score += 1
    
    # ── Lynch signals ─────────────────────────────────────────────────
    # PEG Ratio — most important Lynch number
    if peg_undervalued:
        signals.append(f"PEG {peg_ratio:.2f} — Undervalued vs Growth [Lynch]"); score += 3
    elif peg_fair:
        signals.append(f"PEG {peg_ratio:.2f} — Fairly Valued [Lynch]"); score += 1
    elif peg_overvalued and peg_ratio < 999:
        signals.append(f"PEG {peg_ratio:.2f} — Overvalued vs Growth [Lynch]"); score -= 2

    # Debt check — Lynch: low debt companies can't go bankrupt
    if debt_danger:
        signals.append(f"⛔ Debt/Equity {debt_to_equity:.2f} — DANGER ZONE [Lynch]"); score -= 4
    elif debt_risky:
        signals.append(f"⚠️ Debt/Equity {debt_to_equity:.2f} — High Debt [Lynch]"); score -= 2
    elif debt_safe:
        signals.append(f"Debt/Equity {debt_to_equity:.2f} — Safe Balance Sheet [Lynch]"); score += 1

    # Lynch category
    if lynch_category == "FAST_GROWER":
        signals.append(f"Fast Grower {revenue_growth:.0f}% Revenue Growth [Lynch]"); score += 2
    elif lynch_category == "STALWART":
        signals.append(f"Stalwart {revenue_growth:.0f}% Revenue Growth [Lynch]"); score += 1
    elif lynch_category == "SLOW_GROWER":
        signals.append(f"Slow Grower {revenue_growth:.0f}% — Weak Category [Lynch]"); score -= 1
    elif lynch_category == "DECLINING":
        signals.append(f"⛔ Declining Revenue {revenue_growth:.0f}% [Lynch]"); score -= 3

    # Margin quality
    if margin_strong:
        signals.append(f"Strong Margins {profit_margin:.1f}% — Pricing Power [Lynch]"); score += 2
    elif margin_healthy:
        signals.append(f"Healthy Margins {profit_margin:.1f}% [Lynch]"); score += 1

    # Insider ownership
    if insider_strong:
        signals.append(f"Insider Ownership {insider_pct:.1f}% — Strong Alignment [Lynch]"); score += 2
    elif insider_aligned:
        signals.append(f"Insider Ownership {insider_pct:.1f}% [Lynch]"); score += 1

    # Cash richness
    if cash_rich:
        signals.append(f"Cash Rich — ₹{cash_per_share:.1f} per share [Lynch]"); score += 1

    # Buyback signal
    if buyback_signal:
        signals.append("Share Buyback Detected — Management Confidence [Lynch]"); score += 1

    # Inventory warning — Lynch's early warning
    if inventory_warning:
        signals.append("⚠️ Inventory Growing Faster Than Revenue — Early Warning [Lynch]"); score -= 3

    # ── Elder Triple Screen signals ───────────────────────────────────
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

    # ── Weinstein Stage signals ───────────────────────────────────────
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

    # ── Fisher signals ─────────────────────────────────────────────────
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

    # ── VIX Fear Gauge signals ─────────────────────────────────────────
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
    
    # ── Bulkowski Pattern Statistics ──────────────────────────────────
    # Encyclopedia of Chart Patterns — success rates
    # Flag pattern: 67% success, avg gain 23%
    # Cup and Handle: 61% success, avg gain 34%  
    # Double Bottom: 64% success, avg gain 40%
    # These statistics weight our existing pattern signals

    # Flag pattern = tight consolidation after strong move up
    flag_pole    = float(df["Close"].pct_change(5).iloc[-6]) > 0.08  # 8%+ move
    flag_tight   = float(df["Close"].pct_change().rolling(5).std().iloc[-1]) < 0.01
    bull_flag    = flag_pole and flag_tight and (momentum > 0)

    # Double bottom = two lows at similar price = reversal
    if len(df) >= 20:
        low1 = float(df["Low"].iloc[-20:-10].min())
        low2 = float(df["Low"].iloc[-10:].min())
        double_bottom = abs(low1 - low2) / low1 < 0.03 and price > max(float(df["Close"].iloc[-20:-10].max()), float(df["Close"].iloc[-10:].max())) * 0.98
    else:
        double_bottom = False

    # ── Gap signals ───────────────────────────────────────────────────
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

    # ── Williams %R signals ───────────────────────────────────────────
    if williams_oversold:
        signals.append(f"Williams %R {williams_r:.0f} — Oversold BUY Zone [Williams]"); score += 2
    elif williams_overbought:
        signals.append(f"Williams %R {williams_r:.0f} — Overbought SELL Zone [Williams]"); score -= 2

    if williams_vol_buy and weekly_bull_tide:
        signals.append("Larry Williams Volatility Breakout BUY"); score += 2
    elif williams_vol_sell and weekly_bear_tide:
        signals.append("Larry Williams Volatility Breakdown SELL"); score -= 2

    # ── Earnings Surprise signals ─────────────────────────────────────
    if earnings_beat_big:
        signals.append(f"💥 Earnings Beat +{surprise_pct:.0f}% Surprise — Post-Earnings Drift"); score += 4
    if earnings_miss_big:
        signals.append(f"⚠️ Earnings Miss {surprise_pct:.0f}% — Avoid Post-Earnings"); score -= 3

    # ── PCR signals ───────────────────────────────────────────────────
    if ".NS" in symbol:
        if pcr_bullish:
            signals.append(f"🔥 PCR {pcr} — Extreme Fear in Options — Contrarian BUY [Zweig]"); score += 3
        elif pcr_bearish:
            signals.append(f"⚠️ PCR {pcr} — Extreme Greed in Options — Caution"); score -= 2
        else:
            signals.append(f"PCR {pcr} — Neutral Options Sentiment")

    if ".NS" in symbol and delivery_high:
        signals.append(f"📦 Delivery {delivery_pct:.0f}% — Real Buying"); score += 2
    elif ".NS" in symbol and delivery_low:
        signals.append(f"⚠️ Delivery {delivery_pct:.0f}% — Speculation"); score -= 1

    # ── FII/DII signals ───────────────────────────────────────────────
    if ".NS" in symbol:
        if fii_strong_buy and dii_supporting:
            signals.append(f"🔥 FII+DII Both Buying ₹{fii_net_5d:.0f}Cr — Double Confirmation"); score += 4
        elif fii_strong_buy:
            signals.append(f"FII Strong Buy ₹{fii_net_5d:.0f}Cr last 5 days"); score += 3
        elif fii_buying:
            signals.append(f"FII Net Buying ₹{fii_net_5d:.0f}Cr — Bullish Flow"); score += 2
        elif fii_selling:
            signals.append(f"⚠️ FII Net Selling ₹{fii_net_5d:.0f}Cr — Foreign Outflow"); score -= 3

    # ── Zweig Breadth signals ─────────────────────────────────────────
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

    # ── Relative Strength signals ─────────────────────────────────────
    if rs_leader:
        signals.append(f"⭐ RS Leader +{rs_rating}% vs Index — Outperforming [O'Neil]"); score += 3
    elif rs_laggard:
        signals.append(f"RS Laggard {rs_rating}% vs Index — Underperforming [O'Neil]"); score -= 2
    else:
        signals.append(f"RS Neutral {rs_rating}% vs Index")

    if mkt_stage2:
        signals.append(f"✅ Index Stage 2 +{mkt_return:.1f}% — Green Light"); score += 2
    elif mkt_stage4:
        signals.append(f"⛔ Index Stage 4 {mkt_return:.1f}% — Red Light"); score -= 3

    # ── Sector Rotation signals ───────────────────────────────────────
    if sector_strong and sector_uptrend:
        signals.append(f"🚀 Sector Uptrend +{sec_momentum:.1f}% — Tide Rising"); score += 2
    elif sector_weak and sector_downtrend:
        signals.append(f"⚠️ Sector Downtrend {sec_momentum:.1f}% — Tide Falling"); score -= 2
    elif sector_downtrend:
        signals.append("Sector in Downtrend — Headwind"); score -= 1
    

    # ── 52-Week High Breakout ─────────────────────────────────────────
    if breakout_52w:
        signals.append("🚀 NEW 52-Week High Breakout on Volume — Strongest O'Neil Signal"); score += 5
    elif new_52w_high:
        signals.append("Near 52-Week High with Volume — Breakout Imminent"); score += 3

    # ── Bulkowski signals ─────────────────────────────────────────────
    if bull_flag:
        signals.append("🚩 Bull Flag — Bulkowski 67% Success Rate"); score += 3
    if double_bottom:
        signals.append("🔄 Double Bottom — Bulkowski 64% Success Rate"); score += 3

    # ── Darvas Box signals ────────────────────────────────────────────
    if darvas_breakout_up:
        signals.append("📦 Darvas Box Breakout UP — Smart Money Entry"); score += 4
    if darvas_breakout_down:
        signals.append("📦 Darvas Box Breakdown — Smart Money Exit"); score -= 3
    if inside_box:
        signals.append(f"Inside Darvas Box [{box_bottom:.0f}-{box_top:.0f}] — Coiling"); score += 1

    # ── Livermore Pivot signals ───────────────────────────────────────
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

    # Exit signals
    if three_up_closes:      signals.append("⚠️ 3 Consecutive Up Closes — Exit Signal [Davey #6]")
    if three_down_closes:    signals.append("⚠️ 3 Consecutive Down Closes — Exit Signal [Davey #6]")
    if timed_exit_triggered: signals.append(f"⚠️ Held {bars_held} days — Timed Exit [Davey #3]")
    if gave_back_too_much:   signals.append("⚠️ Gave back peak profit — Exit [Davey #8/#11]")
    if oneil_profit_target and not oneil_hold_exception:
        signals.append(f"💰 +{profit_pct:.1f}% Profit — O'Neil Take Profits Zone"); score += 0
    if oneil_hold_exception:
        signals.append(f"🚀 +{profit_pct:.1f}% in {bars_held} days — O'Neil Hold Exception (fast mover)")

    

    technical_score = round(((score + 12) / 24) * 100, 2)
    confidence = round(0.5 * ml_confidence + 0.3 * technical_score + 0.2 * sentiment_score_norm, 2)

    # ═══════════════════════════════════════════════════════════════════
    # DECISION ENGINE
    # ═══════════════════════════════════════════════════════════════════
    prediction = "HOLD"

    # L1: Timed exit
    if timed_exit_triggered:
        prediction = "HOLD"
        position_tracker.pop(symbol, None)

    # L2: ADX exhausted — no new entries
    elif adx_exhausted:
        prediction = "HOLD"

    # L3: Weinstein Stage 4 — never buy declining stocks
    elif weinstein_stage4:
        prediction = "HOLD"

    # L3b: Weinstein Stage 3 — topping, don't enter new longs
    elif weinstein_stage3 and regime == "TREND_UP":
        prediction = "HOLD"

    # L3c: Elder weekly bear tide — no new buys against weekly trend
    elif weekly_bear_tide and regime == "TREND_UP":
        prediction = "HOLD"

    # L3d: Sector downtrend — don't fight sector headwind
    elif sector_downtrend and regime == "TREND_UP" and not vix_extreme_fear:
        prediction = "HOLD"

    # L3e: RS Laggard — never buy stocks underperforming their index
    elif rs_laggard and regime == "TREND_UP":
        prediction = "HOLD"

    # L3f: Zweig bear market breadth — no new longs when market is sick
    elif breadth_bear:
        prediction = "HOLD"

    # L3g: FII heavy selling — don't buy when foreigners are exiting India
    elif fii_selling and ".NS" in symbol and not vix_extreme_fear:
        prediction = "HOLD"

    # L3h: Market itself in Stage 4 — no new longs
    elif mkt_stage4 and not vix_extreme_fear:
        prediction = "HOLD"

    # L3i: Never average down
    elif (symbol in position_tracker and
          direction == "BUY" and
          price < position_tracker[symbol].get("entry_price", price) * 0.95):
        prediction = "HOLD"
        signals.append("⛔ Livermore: Never Average Down — Price Below Entry")

    # L4: Lynch Debt Danger — never buy companies with massive debt
    # A company with debt/equity above 2 can blow up regardless of technicals
    elif debt_danger:
        prediction = "HOLD"

    # L5: Lynch Declining Revenue — never buy shrinking businesses
    elif lynch_category == "DECLINING":
        prediction = "HOLD"
    
    # L6: Fisher cash flow danger — earnings not backed by real cash
    elif cashflow_danger and prediction == "BUY":
        prediction = "HOLD"

    # L4: Minervini Trend Template — need at least 6/9 for any buy signal
    elif trend_score < 6 and regime == "TREND_UP":
        prediction = "HOLD"

    # L5: Liquidity — skip illiquid stocks
    elif not liquid:
        prediction = "HOLD"

    else:
        # ── TREND_UP ──────────────────────────────────────────────────
        if regime == "TREND_UP":
            if market_top_warning and a_plus_score < 5:
                prediction = "HOLD"
    # else let it through — other filters will catch it
            else:
                buy = False
                if valid_breakout_up and (adx_flat or adx_trending) and atr_breakout_up and vol_breakout and range_contracting: buy = True
                if three_amigos_buy and score_ml >= 0.5 and adx_rising: buy = True
                if pullback_buy and score_ml >= 0.5 and (adx_flat or adx_trending): buy = True
                if new_high_confirm and score_ml >= 0.6 and vol_breakout: buy = True
                if bullish_divergence and score_ml >= 0.5: buy = True
                if bull_tail_bar and score_ml >= 0.5: buy = True
                # G: VCP breakout — Minervini's highest probability setup
                if vcp_setup and vol_breakout and trend_template: buy = True
                # H: VIX extreme fear + stock oversold = best entries
                # Market panic creates best swing trade entries
                if vix_extreme_fear and rsi < 35 and score_ml >= 0.5: buy = True
                # I: Elder Triple Screen — all 3 timeframes aligned
                # This is the highest conviction signal in the system
                if triple_screen_buy and weinstein_stage2: buy = True
                # J: Cup and Handle breakout — O'Neil classic pattern
                if cup_and_handle and trend_score >= 6: buy = True
                # K: Darvas Box breakout — volume confirmed range breakout
                if darvas_breakout_up and trend_score >= 6: buy = True
                # L: Livermore pivot breakout — line of least resistance
                if livermore_breakout and weinstein_stage2 and score_ml >= 0.5: buy = True
                # M: 52-week high breakout — statistically strongest signal
                if breakout_52w and score_ml >= 0.5: buy = True
                # N: Williams %R oversold in uptrend = high probability entry
                if williams_oversold and weekly_bull_tide and score_ml >= 0.5: buy = True
                # O: Gap and hold = strongest intraday confirmation
                if gap_and_hold and trend_score >= 6: buy = True
                # P: Larry Williams volatility breakout
                if williams_vol_buy and williams_oversold and weekly_bull_tide: buy = True
                if buy: prediction = "BUY"

        # ── TREND_DOWN ────────────────────────────────────────────────
        elif regime == "TREND_DOWN":
            sell = False
            if market_top_warning: sell = True
            if valid_breakout_down and (adx_flat or adx_trending) and atr_breakout_dn and vol_breakout: sell = True
            if three_amigos_sell and score_ml <= 0.5 and adx_rising: sell = True
            if pullback_sell and score_ml <= 0.5 and (adx_flat or adx_trending): sell = True
            if new_low_confirm and score_ml <= 0.4 and vol_breakout: sell = True
            if bearish_divergence and score_ml <= 0.5: sell = True
            if sell: prediction = "SELL"

        # ── RANGE ─────────────────────────────────────────────────────
        elif regime == "RANGE":
            if (rsi < 30 or bb_oversold) and mfi_oversold:        prediction = "BUY"
            elif (rsi > 70 or bb_overbought) and mfi_overbought:   prediction = "SELL"
            elif rsi < 30 and bb_oversold:                         prediction = "BUY"
            elif rsi > 70 and bb_overbought:                       prediction = "SELL"
            elif rsi < 30:                                         prediction = "BUY"
            elif rsi > 70:                                         prediction = "SELL"
            elif zscore_oversold and rsi < 40:                     prediction = "BUY"
            elif zscore_overbought and rsi > 60:                   prediction = "SELL"
            # VIX extreme fear + oversold = highest probability reversal
            elif vix_extreme_fear and rsi < 40 and zscore_oversold: prediction = "BUY"

        # ── Exit overrides ────────────────────────────────────────────
        if prediction == "BUY"  and three_down_closes:                   prediction = "HOLD"
        if prediction == "SELL" and three_up_closes:                      prediction = "HOLD"
        if prediction == "BUY"  and pct_exit_long and bars_held > 5:     prediction = "HOLD"
        if gave_back_too_much:                                            prediction = "HOLD"
        # O'Neil profit take — exit at 20-25% unless fast mover
        if oneil_profit_target and not oneil_hold_exception:              prediction = "HOLD"
        if prediction == "BUY"  and bearish_divergence:                   prediction = "HOLD"
        if prediction == "SELL" and bullish_divergence:                   prediction = "HOLD"

    # ── PCR — Put Call Ratio (India only) ────────────────────────────
    if ".NS" in symbol:
        try:
            pcr_data    = get_pcr_data()
            pcr         = pcr_data["pcr"]
            pcr_bullish = pcr_data["pcr_bullish"]
            pcr_bearish = pcr_data["pcr_bearish"]
        except:
            pcr = 1.0; pcr_bullish = False; pcr_bearish = False
    else:
        pcr = 1.0; pcr_bullish = False; pcr_bearish = False

    # ── Delivery % (India only) ───────────────────────────────────────
    if ".NS" in symbol:
        try:
            delv_data     = get_delivery_pct(symbol)
            delivery_pct  = delv_data["delivery_pct"]
            delivery_high = delv_data["delivery_high"]
            delivery_low  = delv_data["delivery_low"]
        except:
            delivery_pct = 0; delivery_high = False; delivery_low = False
    else:
        delivery_pct = 0; delivery_high = False; delivery_low = False

    # ── FII/DII Flow (India only) ─────────────────────────────────────
    # FIIs buying = foreign smart money coming in = bullish
    # FIIs selling = foreign money leaving = bearish
    # When FIIs buy for 5+ consecutive days = strong bull signal
    if ".NS" in symbol:
        try:
            fii_data         = get_fii_dii_data()
            fii_net_today    = fii_data["fii_net_today"]
            fii_net_5d       = fii_data["fii_net_5d"]
            dii_net_5d       = fii_data["dii_net_5d"]
            fii_buying       = fii_net_5d > 0      # FIIs net buyers last 5 days
            fii_selling      = fii_net_5d < -500   # FIIs sold 500cr+ last 5 days
            fii_strong_buy   = fii_net_5d > 2000   # FIIs bought 2000cr+ = very bullish
            dii_supporting   = dii_net_5d > 0      # DIIs also buying = double confirmation
            fii_buying_days  = fii_data["fii_buying_streak"]
        except:
            fii_net_today = 0; fii_net_5d = 0; dii_net_5d = 0
            fii_buying = True; fii_selling = False
            fii_strong_buy = False; dii_supporting = False; fii_buying_days = 0
    else:
        fii_net_today = 0; fii_net_5d = 0; dii_net_5d = 0
        fii_buying = True; fii_selling = False
        fii_strong_buy = False; dii_supporting = False; fii_buying_days = 0

    # ── Zweig Monetary Filter ─────────────────────────────────────────
    # Zweig: "Don't fight the Fed"
    # When Fed cutting rates = bull market for stocks
    # Approximate using 10-year treasury yield direction
    try:
        tnx = yf.download("^TNX", period="3mo", progress=False)
        if not tnx.empty:
            if isinstance(tnx.columns, pd.MultiIndex):
                tnx.columns = tnx.columns.get_level_values(0)
            rate_now   = float(tnx["Close"].iloc[-1])
            rate_3mo   = float(tnx["Close"].iloc[0])
            rates_falling = rate_now < rate_3mo    # rates falling = bullish
            rates_rising  = rate_now > rate_3mo * 1.05  # rates rising 5%+ = bearish
        else:
            rates_falling = False; rates_rising = False
    except:
        rates_falling = False; rates_rising = False

    # ── Zweig Market Breadth ──────────────────────────────────────────
    # What % of stocks are above their 50-day MA?
    # Above 70% = healthy bull market = full position sizing
    # 50-70%    = mixed market = reduce size
    # Below 30% = bear market = no new longs
    # Zweig: "Don't fight the Fed, don't fight the tape"
    try:
        breadth_symbols = [
            "AAPL","MSFT","GOOGL","NVDA","META","AMZN","TSLA","AMD","JPM","V",
            "UNH","JNJ","WMT","XOM","BAC","GS","HD","MCD","KO","PG",
        ] if ".NS" not in symbol else [
            "RELIANCE.NS","TCS.NS","HDFCBANK.NS","INFY.NS","ICICIBANK.NS",
            "SBIN.NS","WIPRO.NS","HCLTECH.NS","AXISBANK.NS","LT.NS",
            "MARUTI.NS","BAJFINANCE.NS","TITAN.NS","ASIANPAINT.NS","ONGC.NS",
            "NTPC.NS","SUNPHARMA.NS","DRREDDY.NS","CIPLA.NS","TATASTEEL.NS",
        ]
        above_ma50 = 0
        for bs in breadth_symbols:
            try:
                bdf = yf.download(bs, period="3mo", progress=False)
                if not bdf.empty:
                    if isinstance(bdf.columns, pd.MultiIndex):
                        bdf.columns = bdf.columns.get_level_values(0)
                    bma50 = float(bdf["Close"].rolling(50).mean().iloc[-1])
                    bprice = float(bdf["Close"].iloc[-1])
                    if bprice > bma50:
                        above_ma50 += 1
            except:
                continue
        breadth_pct      = (above_ma50 / len(breadth_symbols)) * 100
        breadth_bull     = breadth_pct > 70   # healthy market
        breadth_mixed    = 30 <= breadth_pct <= 70
        breadth_bear     = breadth_pct < 30   # avoid new longs
    except:
        pass
        
    # ── Relative Strength vs Index (O'Neil #1 filter) ─────────────────
    # Is this stock outperforming its index over last 3 months?
    # Leaders outperform BEFORE they make big moves
    # RS Rating above 80 = top 20% of all stocks = leader
    try:
        index_sym = "^NSEI" if ".NS" in symbol else "^GSPC"
        idx_df    = yf.download(index_sym, period="3mo", progress=False)
        stk_df    = yf.download(symbol, period="3mo", progress=False)
        if not idx_df.empty and not stk_df.empty:
            if isinstance(idx_df.columns, pd.MultiIndex):
                idx_df.columns = idx_df.columns.get_level_values(0)
            if isinstance(stk_df.columns, pd.MultiIndex):
                stk_df.columns = stk_df.columns.get_level_values(0)
            idx_return  = (float(idx_df["Close"].iloc[-1]) - float(idx_df["Close"].iloc[0])) / float(idx_df["Close"].iloc[0]) * 100
            stk_return  = (float(stk_df["Close"].iloc[-1]) - float(stk_df["Close"].iloc[0])) / float(stk_df["Close"].iloc[0]) * 100
            rs_vs_index = stk_return - idx_return
            rs_leader   = rs_vs_index > 10   # outperforming by 10%+ = leader
            rs_laggard  = rs_vs_index < -10  # underperforming by 10%+ = avoid
            rs_rating   = round(stk_return - idx_return, 1)
        else:
            rs_vs_index = 0; rs_leader = False; rs_laggard = False; rs_rating = 0
    except:
        rs_vs_index = 0; rs_leader = False; rs_laggard = False; rs_rating = 0

    # ── Market Regime — Is the Index itself healthy? ──────────────────
    # Only buy stocks when the overall market is in Stage 2
    # 3 out of 4 stocks follow the index direction
    try:
        mkt_sym = "^NSEI" if ".NS" in symbol else "^GSPC"
        mkt_df  = yf.download(mkt_sym, period="6mo", progress=False)
        if not mkt_df.empty:
            if isinstance(mkt_df.columns, pd.MultiIndex):
                mkt_df.columns = mkt_df.columns.get_level_values(0)
            mkt_ma50  = float(mkt_df["Close"].rolling(50).mean().iloc[-1])
            mkt_ma200 = float(mkt_df["Close"].rolling(200).mean().iloc[-1])
            mkt_price = float(mkt_df["Close"].iloc[-1])
            mkt_stage2 = mkt_price > mkt_ma50 > mkt_ma200
            mkt_stage4 = mkt_price < mkt_ma50 < mkt_ma200
            mkt_return = (mkt_price - float(mkt_df["Close"].iloc[0])) / float(mkt_df["Close"].iloc[0]) * 100
        else:
            mkt_stage2 = True; mkt_stage4 = False; mkt_return = 0
    except:
        mkt_stage2 = True; mkt_stage4 = False; mkt_return = 0

    # ── Sector Rotation Filter ────────────────────────────────────────
    # 3 out of 4 stocks follow their sector
    # Only buy stocks in sectors that are outperforming
    SECTOR_ETFS = {
        # US Sectors
        "AAPL":"XLK","MSFT":"XLK","GOOGL":"XLK","NVDA":"XLK","AMD":"XLK",
        "META":"XLK","INTC":"XLK","QCOM":"XLK","ADBE":"XLK","CRM":"XLK",
        "JPM":"XLF","GS":"XLF","MS":"XLF","BAC":"XLF","V":"XLF","MA":"XLF",
        "LLY":"XLV","UNH":"XLV","JNJ":"XLV","ABBV":"XLV","MRK":"XLV",
        "XOM":"XLE","CVX":"XLE","COP":"XLE",
        "WMT":"XLP","KO":"XLP","PEP":"XLP","PG":"XLP","MCD":"XLP",
        "BA":"XLI","CAT":"XLI","GE":"XLI","HON":"XLI","LMT":"XLI",
        "AMZN":"XLY","TSLA":"XLY","NKE":"XLY","HD":"XLY","MCD":"XLY",
        # India Sectors — use sector indices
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

    try:
        sector_etf = SECTOR_ETFS.get(symbol)
        if sector_etf:
            sec_df = yf.download(sector_etf, period="3mo", progress=False)
            if not sec_df.empty:
                if isinstance(sec_df.columns, pd.MultiIndex):
                    sec_df.columns = sec_df.columns.get_level_values(0)
                sec_ma20  = float(sec_df["Close"].rolling(20).mean().iloc[-1])
                sec_ma50  = float(sec_df["Close"].rolling(50).mean().iloc[-1])
                sec_price = float(sec_df["Close"].iloc[-1])
                sector_uptrend   = sec_price > sec_ma20 > sec_ma50
                sector_downtrend = sec_price < sec_ma20 < sec_ma50
                sec_momentum     = (sec_price - float(sec_df["Close"].iloc[0])) / float(sec_df["Close"].iloc[0]) * 100
                sector_strong    = sec_momentum > 5    # sector up 5%+ in 3 months
                sector_weak      = sec_momentum < -5   # sector down 5%+ in 3 months
            else:
                sector_uptrend = True; sector_downtrend = False
                sector_strong = False; sector_weak = False; sec_momentum = 0
        else:
            sector_uptrend = True; sector_downtrend = False
            sector_strong = False; sector_weak = False; sec_momentum = 0
    except:
        sector_uptrend = True; sector_downtrend = False
        sector_strong = False; sector_weak = False; sec_momentum = 0

    # O'Neil: Never buy stock more than 5% above proper buy point
    # Extended stocks = high risk of failed breakout
    if prediction == "BUY" and pct_from_52w > -2:
        prediction = "HOLD"
        signals.append("⚠️ O'Neil: Stock Extended — More than 5% above buy point")

    # Minervini: Climax top warning
    # Stock up 25%+ in 1-3 weeks = climax run = smart money selling into strength
    climax_run = profit_pct >= 25 and bars_held <= 15
    if climax_run and prediction == "BUY":
        prediction = "HOLD"
        signals.append("⚠️ Minervini: Climax Run — Smart Money Distributing")

    # ── Standard filters ──────────────────────────────────────────────
    if confidence < 52:    prediction = "HOLD"
    if volatility < 0.005: prediction = "HOLD"

    # ── O'Neil 8% Hard Stop ───────────────────────────────────────────
    if symbol in position_tracker:
        ep  = position_tracker[symbol].get("entry_price", price)
        dir_p = position_tracker[symbol].get("direction", "")
        if dir_p == "BUY"  and (ep - price) / ep * 100 >= 8:
            prediction = "HOLD"
            signals.append("⛔ 8% Hard Stop — O'Neil Rule")
            position_tracker.pop(symbol, None)
        elif dir_p == "SELL" and (price - ep) / ep * 100 >= 8:
            prediction = "HOLD"
            signals.append("⛔ 8% Hard Stop — O'Neil Rule")
            position_tracker.pop(symbol, None)

    if prediction == "BUY"  and sentiment_score < -0.2: prediction = "HOLD"
    if prediction == "SELL" and sentiment_score >  0.2: prediction = "HOLD"

    # ── Serial Correlation — Davey Entry #16 ─────────────────────────
    last_trade_data = position_tracker.get("_last_trade", {})
    last_trade_date = last_trade_data.get("date", None)
    if track and last_trade_date:
        days_since = (datetime.now() - last_trade_date).days
        wait_days  = 5 if last_trade_data.get("result","none") == "loss" else 2
        if days_since < wait_days:
            prediction = "HOLD"

    # ── Trailing Stop Calculator ──────────────────────────────────────
    trailing_stop_price = "-"
    if symbol in position_tracker and direction == "BUY":
        ep = position_tracker[symbol].get("entry_price", price)
        profit_pct_now = (price - ep) / ep * 100
        if profit_pct_now >= 40:
            trailing_stop_price = round(price - 2.0 * atr, 2)
        elif profit_pct_now >= 30:
            trailing_stop_price = round(ep * 1.20, 2)
        elif profit_pct_now >= 20:
            trailing_stop_price = round(ep * 1.08, 2)
        elif profit_pct_now >= 10:
            trailing_stop_price = round(ep, 2)
        else:
            trailing_stop_price = round(ep - 1.5 * atr, 2)

    # ── Livermore Pyramiding ──────────────────────────────────────────
    # Add to position when up 10% — only in winners
    # Never add to losers — Livermore's most important rule
    pyramid_signal = False
    pyramid_note   = ""
    if symbol in position_tracker and direction == "BUY":
        ep = position_tracker[symbol].get("entry_price", price)
        profit_now = (price - ep) / ep * 100
        if 10 <= profit_now < 20 and weinstein_stage2 and weekly_bull_tide:
            pyramid_signal = True
            pyramid_note   = f"Livermore: Add to winner +{profit_now:.1f}% — First Pyramid"
        elif 20 <= profit_now < 30 and trend_score >= 8:
            pyramid_signal = True
            pyramid_note   = f"Livermore: Second Pyramid +{profit_now:.1f}% — Strong trend"
    if pyramid_signal:
        signals.append(f"🔺 {pyramid_note}")

    # ── Update tracker ────────────────────────────────────────────────
    if track and prediction in ("BUY","SELL"):
        last_trade_time = datetime.now()
        position_tracker[symbol] = {
            "bars_held": 0, "entry_price": price,
            "direction": prediction, "peak_profit": 0.0,
        }
        position_tracker["_last_trade"] = {
            "date": datetime.now(), "result": "win", "symbol": symbol,
        }
    elif symbol in position_tracker:
        position_tracker[symbol]["bars_held"] += 1

    # ── Trade plan ────────────────────────────────────────────────────
    support    = float(df["Low"].rolling(20).min().iloc[-1])
    resistance = float(df["High"].rolling(20).max().iloc[-1])
    capital        = 100000
    # Tharp position sizing — dynamic based on market type
    # Volatile markets = smaller size, quiet markets = normal size
    if vol_extreme:
        risk_per_trade = 0.01
    elif vol_spike:
        risk_per_trade = 0.015
    elif a_plus_setup:
        risk_per_trade = 0.03   # 3% on A+ setups — Tharp: size up on quality
    else:
        risk_per_trade = 0.02

    if prediction == "BUY":
        entry = round(price, 2)
        stop_loss = round(entry * 0.92, 2)
        target = round(entry * 1.16, 2)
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

    if prediction in ("BUY","SELL"):
        trade = {"time": str(datetime.now()), "symbol": symbol, "prediction": prediction,
                 "price": round(price,2), "confidence": confidence, "regime": regime,
                 "target": target, "stop_loss": stop_loss, "position_size": position_size}
        paper_trades.append(trade); open_positions.append(trade)

    # ── AI analysis ───────────────────────────────────────────────────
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

    ai_analysis  = analyze_stock_ai(symbol, trend, round(rsi,2), prediction, confidence)
    ai_analysis += "\n\nReasons:\n" + ", ".join(reason)

    info       = get_stock_info(symbol)
    best_model = max([("Decision Tree",dt_prob),("Random Forest",rf_prob),
                      ("Logistic",lr_prob),("XGBoost",xgb_prob)], key=lambda x: x[1])[0]

    return {
        "symbol": symbol, "sentiment_score": sentiment_score,
        "best_model": best_model,
        "company": info.get("name", symbol),
        "price": round(price, 2), "prediction": prediction, "confidence": confidence,
        "confidence_breakdown": {"ml_confidence": ml_confidence,
                                 "technical_score": technical_score, "agreement": agreement},
        "signals": signals,
        "trade_plan": {
            "entry":             entry,
            "stop_loss":         stop_loss,
            "target":            target,
            "risk_reward":       rr,
            "position_size":     position_size,
            "capital_used":      capital_used,
            "risk_per_trade_pct": int(risk_per_trade * 100),
            # Tharp R-Multiple framework
            "r_risk":   round(abs(entry - stop_loss), 2) if prediction != "HOLD" else 0,
            "r_target": round(abs(target - entry) / abs(entry - stop_loss), 2) if prediction != "HOLD" and abs(entry - stop_loss) > 0 else 0,
            "tharp_note": f"Risk 1R to make {rr}R" if prediction != "HOLD" else "No trade",
        },
        "ai_analysis": ai_analysis,
        "sentiment": {"score_raw": sentiment_score, "score_normalized": sentiment_score_norm},
        "breakout": {"recent_high": recent_high, "recent_low": recent_low,
                     "is_breakout_up": is_breakout_up, "is_breakout_down": is_breakout_down},
        "breakout_quality": {"valid_up": valid_breakout_up, "valid_down": valid_breakout_down},
        "fundamental": {
            "eps_growth":        round(eps_growth, 2),
            "eps_accelerating":  eps_accelerating,
            "eps_decelerating":  eps_decelerating,
            "annual_growth_ok":  annual_growth_ok,
            "roe":               round(roe, 2),
            "roe_strong":        roe_strong,
        },
        "davey_signals": {
            "rsi": round(rsi, 2),
            "trend_score_num": trend_score,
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
            "vix": round(vix, 2),
            "vix_zone": "EXTREME_FEAR" if vix_extreme_fear else "HIGH_FEAR" if vix_high_fear else "COMPLACENCY" if vix_complacency else "NEUTRAL",
            "triple_screen_buy":  triple_screen_buy,
            "triple_screen_sell": triple_screen_sell,
            "weekly_bull_tide":   weekly_bull_tide,
            "weinstein_stage":    1 if weinstein_stage1 else 2 if weinstein_stage2 else 3 if weinstein_stage3 else 4 if weinstein_stage4 else 0,
            "weinstein_breakout": weinstein_breakout,
            # Lynch fundamental data — shown on frontend
            "lynch_data": {
                "peg_ratio":        round(peg_ratio, 2) if peg_ratio < 999 else "N/A",
                "peg_zone":         "UNDERVALUED" if peg_undervalued else "FAIR" if peg_fair else "OVERVALUED",
                "debt_to_equity":   round(debt_to_equity, 2),
                "debt_zone":        "DANGER" if debt_danger else "RISKY" if debt_risky else "SAFE",
                "lynch_category":   lynch_category,
                "revenue_growth":   round(revenue_growth, 1),
                "profit_margin":    round(profit_margin, 1),
                "insider_pct":      round(insider_pct, 1),
                "cash_per_share":   round(cash_per_share, 2),
                "buyback_signal":   buyback_signal,
                "inventory_warning": inventory_warning,
                "fisher_score":       fisher_score,
                "fisher_quality":     "OUTSTANDING" if fisher_outstanding else "GOOD" if fisher_good else "WEAK",
                "cashflow_quality":   cashflow_quality,
                "rd_ratio":           round(rd_ratio, 1),
                "free_cashflow":      round(free_cashflow, 0),
            },
            "trend_template": trend_template,
            "trend_score": f"{trend_score}/9",
            "weinstein_stage2": weinstein_stage2,
            "weinstein_stage4": weinstein_stage4,
            "vcp_setup": vcp_setup,
            "ma150": round(ma150, 2),
            "ma200": round(ma200, 2),
            "sector_uptrend":  sector_uptrend,
            "mkt_stage2": mkt_stage2,
            "mkt_stage4": mkt_stage4,
            "mkt_return": round(mkt_return, 1),
            "sector_momentum": round(sec_momentum, 1),
            "rs_vs_index":  rs_rating,
            "rs_leader":    rs_leader,
            "rs_laggard":   rs_laggard,
            "pcr":          pcr,
            "pcr_bullish":  pcr_bullish,
            "pcr_bearish":  pcr_bearish,
            "fii_net_5d":      round(fii_net_5d, 0),
            "fii_buying":      fii_buying,
            "fii_selling":     fii_selling,
            "dii_supporting":  dii_supporting,
            "gap_up":       gap_up,
            "gap_down":     gap_down,
            "gap_and_hold": gap_and_hold,
            "gap_and_fail": gap_and_fail,
            "breadth_pct":   round(breadth_pct, 1),
            "breadth_bull":  breadth_bull,
            "breadth_bear":  breadth_bear,
            "breakout_52w":      breakout_52w,
            "earnings_beat_big": earnings_beat_big,
            "surprise_pct":      round(surprise_pct, 1),
            "darvas_breakout_up":   darvas_breakout_up,
            "darvas_inside_box":    inside_box,
            "darvas_box_top":       round(box_top, 2),
            "darvas_box_bottom":    round(box_bottom, 2),
            "livermore_breakout":   livermore_breakout,
            "livermore_support":    livermore_support,
            "pivot_high":           round(pivot_high, 2),
            "pivot_low":            round(pivot_low, 2),
        },
        "models": {"decision_tree":     "BUY" if dt_pred==1 else "SELL",
                   "random_forest":     "BUY" if rf_pred==1 else "SELL",
                   "logistic":          "BUY" if lr_pred==1 else "SELL",
                   "xgboost":           "BUY" if xgb_pred==1 else "SELL",
                   "gradient_boosting": "BUY" if gb_pred==1 else "SELL"},
        "votes": int(votes), "regime": regime, "score": int(score),
        "a_plus_setup": a_plus_setup, "a_plus_score": a_plus_score,
        "pyramid_signal": pyramid_signal,
        "pyramid_note":   pyramid_note,
        "explainability": shap_sorted,
        "market_structure": {"support": round(support,2), "resistance": round(resistance,2), "atr": round(atr,2)},
        "trailing_stop_price": trailing_stop_price,
        "profit_pct_current":  round(profit_pct, 2),
    }

@app.get("/scan")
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
        "MARICO.NS","BERGEPAINT.NS","MUTHOOTFIN.NS","CHOLAFIN.NS","TATAMOTORS.NS",
        # NIFTY MIDCAP
        "PERSISTENT.NS","COFORGE.NS","MPHASIS.NS","IRCTC.NS","RVNL.NS",
        "SUZLON.NS","RECLTD.NS","PFC.NS","IRFC.NS","HUDCO.NS",
        "CANBK.NS","BANKBARODA.NS","UNIONBANK.NS","TATACOMM.NS","HFCL.NS",
        "APOLLOHOSP.NS","FORTIS.NS","MAXHEALTH.NS","LUPIN.NS","TORNTPHARM.NS",
        "MANKIND.NS","AUROPHARMA.NS","IPCALAB.NS","ALKEM.NS","LAURUSLABS.NS",
        "TATAPOWER.NS","ADANIGREEN.NS","NHPC.NS","SJVN.NS","IREDA.NS",
        "JUBLFOOD.NS","WESTLIFE.NS","DEVYANI.NS","INDHOTEL.NS","EIHOTEL.NS",
        "NMDC.NS","HINDALCO.NS","VEDL.NS","COALINDIA.NS","SAIL.NS",
        "ICICIPRULI.NS","SBILIFE.NS","HDFCLIFE.NS","STARHEALTH.NS","HDFCAMC.NS",
        "ANGELONE.NS","CDSL.NS","CAMS.NS","KFINTECH.NS","360ONE.NS",
        "ZOMATO.NS","NYKAA.NS","POLICYBZR.NS","PAYTM.NS","DELHIVERY.NS",
        "NAUKRI.NS","INDIAMART.NS","TRENT.NS","DMART.NS","MCX.NS",
        "TATACHEM.NS","DEEPAKNTR.NS","NAVINFLUOR.NS","AARTI.NS","FINEORG.NS",
        "GMRINFRA.NS","IRB.NS","KNRCON.NS","NBCC.NS","RITES.NS","PNCINFRA.NS",
        "RAILTEL.NS","KALYANKJIL.NS","SENCO.NS","TRENT.NS","APLAPOLLO.NS",
        "SUNTV.NS","ZEEL.NS","PVRINOX.NS","JUBLFOOD.NS","SAPPHIRE.NS",
        "MOTILALOS.NS","IIFL.NS","FIVESTAR.NS","CREDITACC.NS","ARMANFIN.NS",
        "TORNTPOWER.NS","CESC.NS","RPOWER.NS","JPPOWER.NS","INDIGRID.NS",
        "MOIL.NS","NATIONALUM.NS","WELCORP.NS","RATNAMANI.NS","ASTRAL.NS",
        "POLYCAB.NS","KEI.NS","FINOLEX.NS","MOTHERSON.NS","BALKRISIND.NS",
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
        "ROSS","KO","PEP","PG","MDLZ","HSY","GIS","DG","DLTR",
        # US ENERGY + INDUSTRIAL
        "XOM","CVX","COP","SLB","HAL","BA","CAT","DE","GE","HON","MMM","LMT","RTX",
        # GLOBAL
        "TSM","ASML","NVO","BABA","JD","PDD","SONY","TM","SAP",
    ]

    buy_signals = []
    errors      = []
    from concurrent.futures import ThreadPoolExecutor, as_completed

    def scan_one(s):
        try:
            res = predict(s, track=False)
            if res is None or "error" in res:
                return None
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
        "MARICO.NS","BERGEPAINT.NS","MUTHOOTFIN.NS","CHOLAFIN.NS","TATAMOTORS.NS",
        # NIFTY MIDCAP
        "PERSISTENT.NS","COFORGE.NS","MPHASIS.NS","IRCTC.NS","RVNL.NS",
        "SUZLON.NS","RECLTD.NS","PFC.NS","IRFC.NS","HUDCO.NS",
        "CANBK.NS","BANKBARODA.NS","UNIONBANK.NS","TATACOMM.NS","HFCL.NS",
        "APOLLOHOSP.NS","FORTIS.NS","MAXHEALTH.NS","LUPIN.NS","TORNTPHARM.NS",
        "MANKIND.NS","AUROPHARMA.NS","IPCALAB.NS","ALKEM.NS","LAURUSLABS.NS",
        "TATAPOWER.NS","ADANIGREEN.NS","NHPC.NS","SJVN.NS","IREDA.NS",
        "JUBLFOOD.NS","WESTLIFE.NS","DEVYANI.NS","INDHOTEL.NS","EIHOTEL.NS",
        "NMDC.NS","HINDALCO.NS","VEDL.NS","COALINDIA.NS","SAIL.NS",
        "ICICIPRULI.NS","SBILIFE.NS","HDFCLIFE.NS","STARHEALTH.NS","HDFCAMC.NS",
        "ANGELONE.NS","CDSL.NS","CAMS.NS","KFINTECH.NS","360ONE.NS",
        "ZOMATO.NS","NYKAA.NS","POLICYBZR.NS","PAYTM.NS","DELHIVERY.NS",
        "NAUKRI.NS","INDIAMART.NS","TRENT.NS","DMART.NS","MCX.NS",
        "TATACHEM.NS","DEEPAKNTR.NS","NAVINFLUOR.NS","AARTI.NS","FINEORG.NS",
        "GMRINFRA.NS","IRB.NS","KNRCON.NS","NBCC.NS","RITES.NS","PNCINFRA.NS",
        "RAILTEL.NS","KALYANKJIL.NS","SENCO.NS","TRENT.NS","APLAPOLLO.NS",
        "SUNTV.NS","ZEEL.NS","PVRINOX.NS","JUBLFOOD.NS","SAPPHIRE.NS",
        "MOTILALOS.NS","IIFL.NS","FIVESTAR.NS","CREDITACC.NS","ARMANFIN.NS",
        "TORNTPOWER.NS","CESC.NS","RPOWER.NS","JPPOWER.NS","INDIGRID.NS",
        "MOIL.NS","NATIONALUM.NS","WELCORP.NS","RATNAMANI.NS","ASTRAL.NS",
        "POLYCAB.NS","KEI.NS","FINOLEX.NS","MOTHERSON.NS","BALKRISIND.NS",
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
        "ROSS","KO","PEP","PG","MDLZ","HSY","GIS","DG","DLTR",
        # US ENERGY + INDUSTRIAL
        "XOM","CVX","COP","SLB","HAL","BA","CAT","DE","GE","HON","MMM","LMT","RTX",
        # GLOBAL
        "TSM","ASML","NVO","BABA","JD","PDD","SONY","TM","SAP",
    ]
    results = []
    for s in symbols:
        try:
            import signal as sig
            res = predict(s, track=False)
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
    df = get_stock_data(symbol)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.loc[:, ~df.columns.duplicated()]
    if df.empty: return {"error": "Invalid symbol"}
    df = prepare_features(df)
    if len(df) < 150: return {"error": "Not enough data"}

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
        return {"error": "Not enough training data"}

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
        return {"error": "No trades generated"}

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
    profit_factor = round(gross_wins / gross_losses, 2) if gross_losses > 0 else 999

    return {
        "symbol":         symbol,
        "method":         "walk_forward — trained on 70%, tested on unseen 30%",
        "accuracy":       accuracy,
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
        "honest_note":    "This accuracy is real — model never saw test data",
    }


@app.get("/simulate-profit")
def simulate_profit(symbol: str = "AAPL"):
    df = get_stock_data(symbol); df = prepare_features(df)
    capital = 100000
    for i in range(50, len(df)-1):
        row = df.iloc[i]
        feat = pd.DataFrame([row[["RSI","MA20","MA50","momentum","volatility"]]])
        f    = scaler.transform(feat)
        pred = rf_model.predict(f)[0]
        nxt  = float(df.iloc[i+1]["Close"]); cur = float(row["Close"])
        capital += (nxt-cur) if pred==1 else (cur-nxt)
    return {"final_capital": round(capital,2), "profit": round(capital-100000,2)}


@app.get("/model-stats")
def model_stats(symbol: str = "AAPL"):
    from sklearn.metrics import confusion_matrix, accuracy_score
    df = get_stock_data(symbol)
    if isinstance(df.columns, pd.MultiIndex): df.columns = df.columns.get_level_values(0)
    df = df.loc[:, ~df.columns.duplicated()]
    if df.empty: return {"error": "Invalid symbol"}
    df = prepare_features(df)
    if len(df) < 100: return {"error": "Not enough data"}
    y_true=[]; dt_p=[]; rf_p=[]; lr_p=[]; xgb_p=[]
    for i in range(50, len(df)-1):
        row  = df.iloc[i].copy()
        feat = pd.DataFrame([row[["RSI","MA20","MA50","momentum","volatility"]]])
        f    = scaler.transform(feat)
        actual = 1 if float(df.iloc[i+1]["Close"]) > float(row["Close"]) else 0
        y_true.append(actual)
        dt_p.append(dt_model.predict(f)[0]); rf_p.append(rf_model.predict(f)[0])
        lr_p.append(lr_model.predict(f)[0]); xgb_p.append(xgb_model.predict(f)[0])
    global model_weights
    accs = {"dt": accuracy_score(y_true,dt_p), "rf": accuracy_score(y_true,rf_p),
            "lr": accuracy_score(y_true,lr_p), "xgb": accuracy_score(y_true,xgb_p)}
    total = sum(accs.values())
    model_weights = {k: v/total for k,v in accs.items()}
    return {"decision_tree_accuracy": round(accs["dt"]*100,2),
            "random_forest_accuracy": round(accs["rf"]*100,2),
            "logistic_accuracy":      round(accs["lr"]*100,2),
            "xgboost_accuracy":       round(accs["xgb"]*100,2),
            "weights": model_weights,
            "decision_tree_cm": confusion_matrix(y_true,dt_p).tolist(),
            "random_forest_cm": confusion_matrix(y_true,rf_p).tolist(),
            "logistic_cm":      confusion_matrix(y_true,lr_p).tolist()}


@app.get("/portfolio-backtest")
def portfolio_backtest(mode: str = "simple"):
    symbols = ["AAPL","TSLA","MSFT","GOOGL","AMZN","RELIANCE.NS","TCS.NS","INFY.NS"]
    initial = capital = bh = rand = 10000.0; history = []
    if mode == "simple":
        for s in symbols:
            try:
                df = get_stock_data(s); df = prepare_features(df)
                if len(df) < 60: continue
                row  = df.iloc[-2]
                feat = pd.DataFrame([row[["RSI","MA20","MA50","momentum","volatility"]]])
                f    = scaler.transform(feat)
                sc   = (dt_model.predict(f)[0]*model_weights["dt"] +
                        rf_model.predict(f)[0]*model_weights["rf"] +
                        lr_model.predict(f)[0]*model_weights["lr"] +
                        xgb_model.predict(f)[0]*model_weights["xgb"])
                if sc >= 0.55: pred=1
                elif sc < 0.45: pred=0
                else: continue
                cur=float(df.iloc[-2]["Close"]); nxt=float(df.iloc[-1]["Close"])
                slip=0.001
                change = ((nxt*(1-slip)-cur*(1+slip))/(cur*(1+slip))) if pred==1 else ((cur*(1-slip)-nxt*(1+slip))/(cur*(1-slip)))
                pnl = capital*0.2*change; capital += pnl; history.append(pnl)
                bh   += bh   * ((nxt-cur)/cur)
                rand += rand * random.uniform(-0.02, 0.02)
            except: continue
    elif mode == "rolling":
        cache = {}
        for s in symbols:
            try:
                df = get_stock_data(s); df = prepare_features(df); cache[s] = df
            except: continue
        for step in range(50,100):
            changes=[]; bh_ch=[]
            for s in symbols:
                df = cache.get(s)
                if df is None or len(df) < step+2: continue
                try:
                    row  = df.iloc[step]
                    feat = pd.DataFrame([row[["RSI","MA20","MA50","momentum","volatility"]]])
                    f    = scaler.transform(feat)
                    sc   = (dt_model.predict(f)[0]*model_weights["dt"] +
                            rf_model.predict(f)[0]*model_weights["rf"] +
                            lr_model.predict(f)[0]*model_weights["lr"] +
                            xgb_model.predict(f)[0]*model_weights["xgb"])
                    if sc >= 0.6: pred=1
                    elif sc <= 0.4: pred=0
                    else: continue
                    p0=float(df.iloc[step]["Close"]); p1=float(df.iloc[step+1]["Close"])
                    changes.append((p1-p0)/p0 if pred==1 else (p0-p1)/p0)
                    bh_ch.append((p1-p0)/p0)
                except: continue
            if changes: avg=sum(changes)/len(changes); capital+=capital*avg; history.append(capital*avg)
            if bh_ch: bh += bh*(sum(bh_ch)/len(bh_ch))
            rand += rand*random.uniform(-0.02,0.02)
    wins=sum(1 for h in history if h>0); total=len(history)
    win_rate=(wins/total*100) if total else 0
    peak=cap_t=float(initial); dd=0.0
    for h in history:
        cap_t+=h; peak=max(peak,cap_t); dd=min(dd,(cap_t-peak)/peak)
    arr=np.array(history)
    sharpe=round(np.mean(arr)/np.std(arr),2) if len(arr)>1 and np.std(arr)!=0 else 0
    log_experiment("v3_canslim",f"mode={mode}",{
        "return_pct": round((capital-initial)/initial*100,2),
        "sharpe_ratio": sharpe, "win_rate": win_rate, "max_drawdown": dd})
    return {"mode": mode,
            "your_strategy": {"final_capital": round(capital,2), "return_pct": round((capital-initial)/initial*100,2)},
            "buy_and_hold":   {"final_capital": round(bh,2),     "return_pct": round((bh-initial)/initial*100,2)},
            "random_strategy":{"final_capital": round(rand,2),   "return_pct": round((rand-initial)/initial*100,2)},
            "sharpe_ratio": sharpe, "win_rate": round(win_rate,2),
            "max_drawdown": round(dd*100,2), "trades": total}

@app.get("/morning-scan")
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
        "MARICO.NS","COALINDIA.NS","HINDALCO.NS","TATAMOTORS.NS","VEDL.NS",
        # NIFTY MIDCAP 150
        "PERSISTENT.NS","COFORGE.NS","MPHASIS.NS","IRCTC.NS","RVNL.NS",
        "SUZLON.NS","RECLTD.NS","PFC.NS","IRFC.NS","HUDCO.NS",
        "CANBK.NS","BANKBARODA.NS","UNIONBANK.NS","TATACOMM.NS","HFCL.NS",
        "APOLLOHOSP.NS","FORTIS.NS","MAXHEALTH.NS","LUPIN.NS","TORNTPHARM.NS",
        "MANKIND.NS","AUROPHARMA.NS","IPCALAB.NS","ALKEM.NS","LAURUSLABS.NS",
        "TATAPOWER.NS","ADANIGREEN.NS","NHPC.NS","SJVN.NS","IREDA.NS",
        "JUBLFOOD.NS","INDHOTEL.NS","NMDC.NS","BERGEPAINT.NS","MUTHOOTFIN.NS",
        "CHOLAFIN.NS","ICICIPRULI.NS","SBILIFE.NS","HDFCLIFE.NS","HDFCAMC.NS",
        "ANGELONE.NS","CDSL.NS","CAMS.NS","ZOMATO.NS","NAUKRI.NS",
        "TRENT.NS","DMART.NS","MCX.NS","TATACHEM.NS","DEEPAKNTR.NS",
        "POLYCAB.NS","KEI.NS","ASTRAL.NS","RATNAMANI.NS","APLAPOLLO.NS",
        "BALKRISIND.NS","MOTHERSON.NS","APOLLOTYRE.NS","MRF.NS","CEATLTD.NS",
        "BIOCON.NS","GLAND.NS","GRANULES.NS","NATCOPHARM.NS","AJANTPHARM.NS",
        "PIIND.NS","NAVINFLUOR.NS","FINEORG.NS","AARTI.NS","SUMICHEM.NS",
        "GMRINFRA.NS","IRB.NS","KNRCON.NS","NBCC.NS","RITES.NS","PNCINFRA.NS",
        "RAILTEL.NS","TORNTPOWER.NS","CESC.NS","INDIGRID.NS",
        "MOIL.NS","NATIONALUM.NS","WELCORP.NS","JKTYRE.NS",
        "MOTILALOS.NS","IIFL.NS","FIVESTAR.NS","CREDITACC.NS",
        "KFINTECH.NS","360ONE.NS","NYKAA.NS","POLICYBZR.NS","PAYTM.NS",
        "DELHIVERY.NS","INDIAMART.NS","FINOLEX.NS","SAPPHIRE.NS",
        # NIFTY SMALLCAP — high momentum targets
        "RVNL.NS","IRFC.NS","HUDCO.NS","HFCL.NS","RAILTEL.NS",
        "SJVN.NS","IREDA.NS","NBCC.NS","RITES.NS","PNCINFRA.NS",
        "KALYANKJIL.NS","SENCO.NS","WESTLIFE.NS","DEVYANI.NS","EIHOTEL.NS",
        "RPOWER.NS","JPPOWER.NS","SAIL.NS","NMDC.NS","MOIL.NS",
        "TATACHEM.NS","DEEPAKNTR.NS","AARTI.NS","FINEORG.NS","NAVINFLUOR.NS",
        "IPCALAB.NS","LAURUSLABS.NS","GRANULES.NS","NATCOPHARM.NS","AJANTPHARM.NS",
        "WELCORP.NS","RATNAMANI.NS","JKTYRE.NS","CEATLTD.NS","APOLLOTYRE.NS",
        "MOTHERSON.NS","FINOLEX.NS","APLAPOLLO.NS","BALKRISIND.NS",
        "CREDITACC.NS","ARMANFIN.NS","FIVESTAR.NS","CHOLAFIN.NS","MUTHOOTFIN.NS",
        "SUNTV.NS","ZEEL.NS","PVRINOX.NS","INDHOTEL.NS","WESTLIFE.NS",
        "GMRINFRA.NS","IRB.NS","KNRCON.NS","INDIGRID.NS",
        # BANKING & FINANCE
        "HDFCBANK.NS","ICICIBANK.NS","SBIN.NS","KOTAKBANK.NS","AXISBANK.NS",
        "BAJFINANCE.NS","BAJAJFINSV.NS","CHOLAFIN.NS","MUTHOOTFIN.NS",
        "ICICIPRULI.NS","SBILIFE.NS","HDFCLIFE.NS","HDFCAMC.NS",
        "ANGELONE.NS","CDSL.NS","CAMS.NS","KFINTECH.NS","360ONE.NS",
        "IIFL.NS","MOTILALOS.NS","FIVESTAR.NS","CREDITACC.NS","ARMANFIN.NS",
        "CANBK.NS","BANKBARODA.NS","UNIONBANK.NS","INDIANB.NS","FEDERALBNK.NS",
        "IDFCFIRSTB.NS","BANDHANBNK.NS","AUBANK.NS","RBLBANK.NS",
        # IT & TECH
        "TCS.NS","INFY.NS","WIPRO.NS","HCLTECH.NS","TECHM.NS",
        "PERSISTENT.NS","COFORGE.NS","MPHASIS.NS","LTIM.NS","OFSS.NS",
        "TATAELXSI.NS","KPITTECH.NS","ZENSARTECH.NS","NIITTECH.NS",
        # PHARMA
        "SUNPHARMA.NS","DRREDDY.NS","CIPLA.NS","LUPIN.NS","MANKIND.NS",
        "AUROPHARMA.NS","IPCALAB.NS","ALKEM.NS","LAURUSLABS.NS","BIOCON.NS",
        "GLAND.NS","GRANULES.NS","NATCOPHARM.NS","AJANTPHARM.NS","TORNTPHARM.NS",
        "DIVISLAB.NS","ABBOTINDIA.NS","PFIZER.NS","SANOFI.NS",
        # AUTO
        "MARUTI.NS","TATAMOTORS.NS","HEROMOTOCO.NS","EICHERMOT.NS","BAJAJ-AUTO.NS",
        "MOTHERSON.NS","BALKRISIND.NS","APOLLOTYRE.NS","MRF.NS","CEATLTD.NS","JKTYRE.NS",
        # INFRA & PSU
        "LT.NS","NTPC.NS","POWERGRID.NS","TATAPOWER.NS","ADANIGREEN.NS",
        "NHPC.NS","SJVN.NS","IREDA.NS","RVNL.NS","IRFC.NS","HUDCO.NS",
        "NBCC.NS","RITES.NS","PNCINFRA.NS","RAILTEL.NS","GMRINFRA.NS","IRB.NS",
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
        "PANW","FTNT","S","CYBR","TENB","RPM",
        # US CONSUMER TECH
        "NFLX","SPOT","RBLX","COIN","HOOD","SOFI","UBER","DASH","ABNB","BKNG",
        "EXPE","LYFT","AFRM","UPST","ETSY","PINS","SNAP","RDDT",
        # US FINANCE
        "JPM","GS","MS","BAC","WFC","C","BLK","SCHW","AXP","V","MA","PYPL",
        "COIN","SQ","HOOD","SOFI","NU","AFRM",
        # US HEALTHCARE + BIOTECH
        "LLY","UNH","JNJ","ABBV","MRK","AMGN","VRTX","ISRG","REGN","MRNA",
        "BIIB","GILD","BMY","PFE","DXCM","SYK","MDT","BSX","ILMN","ALGN",
        "INCY","SGEN","EXEL","NKTR","RARE",
        # US CONSUMER
        "WMT","TGT","COST","HD","LOW","MCD","SBUX","NKE","LULU","TJX",
        "ROSS","KO","PEP","PG","MDLZ","HSY","GIS","DG","DLTR","ULTA",
        "ROST","BURL","GPS","ANF","AEO",
        # US ENERGY
        "XOM","CVX","COP","SLB","HAL","EOG","PXD","MPC","VLO","PSX",
        "OXY","DVN","FANG","APA","HES",
        # US INDUSTRIAL + DEFENCE
        "BA","CAT","DE","GE","HON","MMM","LMT","RTX","NOC","GD",
        "ITW","EMR","ROK","PH","CMI","TDG","HWM","TXT",
        # US SEMICONDUCTOR
        "NVDA","AMD","INTC","AVGO","QCOM","TXN","MU","AMAT","KLAC","LRCX",
        "MRVL","ARM","MCHP","SWKS","QRVO","ONTO","ACLS","WOLF",
        # US REAL ESTATE + REIT
        "AMT","PLD","CCI","EQIX","DLR","O","WELL","VTR","SPG","PSA",
        # US EV + CLEAN ENERGY
        "TSLA","RIVN","LCID","NIO","XPEV","LI","FSR","CHPT","BLNK","EVGO",
        "ENPH","SEDG","RUN","FSLR","ARRY","SPWR",
        # GLOBAL ADR
        "TSM","ASML","NVO","BABA","JD","PDD","SONY","TM","SAP",
        "BIDU","NTES","SE","GRAB","GRAB","MELI","NU","GLOB",
    ]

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
    """
    Van Tharp — R-Multiple and Expectancy Calculator
    Shows real edge of the system on this stock
    """
    df = get_stock_data(symbol)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.loc[:, ~df.columns.duplicated()]
    if df.empty: return {"error": "Invalid symbol"}
    df = prepare_features(df)
    if len(df) < 100: return {"error": "Not enough data"}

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
        return {"error": "Not enough trades"}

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
    profit_factor = round(gross_wins / gross_losses, 2) if gross_losses > 0 else 999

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