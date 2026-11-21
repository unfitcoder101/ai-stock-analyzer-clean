"""
Single source of truth for the 22 ML model input features.

Both the offline trainer (train.py) and the API server (main.py) build model
inputs with compute_model_features(), so training and serving cannot drift.

The rule engine in main.py computes many more indicator columns; those are
NOT model inputs and stay in main.prepare_features().

Every feature here only uses the current bar and earlier bars (rolling windows
and positive shifts). Livermore pivots are causal: a pivot at bar t-2 is only
confirmed once bars t-1 and t have closed.
"""

import numpy as np
import pandas as pd

# Absolute-price definitions used by the original model; the five price-level
# columns are replaced by scale-free ratios below (see _RATIO).
_BASE_FEATURE_COLS = [
    "RSI","MA20","MA50","MA150","MA200",
    "momentum","momentum_short","volatility",
    "ATR","ADX","BB_pos","vol_ratio","zscore",
    "trend_score","MFI","stoch_k",
    "williams_r","darvas_breakout_up","livermore_breakout",
    "gap_and_hold","new_52w_high","breakout_52w"
]

_RATIO = {"MA20": "dist_MA20", "MA50": "dist_MA50", "MA150": "dist_MA150", "MA200": "dist_MA200", "ATR": "ATR_pct"}

# Exact names and order expected by scaler.pkl / the five models / feature_cols.pkl
MODEL_FEATURES = [_RATIO.get(c, c) for c in _BASE_FEATURE_COLS]

# 52-week lookback; also the warm-up needed before every feature is defined
LOOKBACK_52W = 252


class FeatureMismatchError(ValueError):
    """Raised when a feature frame or saved feature list does not match MODEL_FEATURES."""


def _prepare_features_raw(df):
    if df is None or df.empty or "Close" not in df.columns:
        return pd.DataFrame()
    df = df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.loc[:, ~df.columns.duplicated()]
    df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
    df.dropna(subset=["Close"], inplace=True)

    df["MA20"]  = df["Close"].rolling(20).mean()
    df["MA50"]  = df["Close"].rolling(50).mean()
    df["MA150"] = df["Close"].rolling(150).mean()
    df["MA200"] = df["Close"].rolling(200).mean()

    delta = df["Close"].diff()
    gain  = delta.clip(lower=0).rolling(14).mean()
    loss  = (-delta.clip(upper=0)).rolling(14).mean()
    df["RSI"]            = 100 - (100 / (1 + gain / loss))
    df["volatility"]     = df["Close"].pct_change().rolling(10).std()
    df["momentum"]       = df["Close"].pct_change(10)
    df["momentum_short"] = df["Close"].pct_change(3)

    df["high_low"]   = df["High"] - df["Low"]
    df["high_close"] = abs(df["High"] - df["Close"].shift())
    df["low_close"]  = abs(df["Low"]  - df["Close"].shift())
    df["tr"]         = df[["high_low","high_close","low_close"]].max(axis=1)
    df["ATR"]        = df["tr"].rolling(14).mean()

    plus_dm  = df["High"].diff().clip(lower=0)
    minus_dm = (-df["Low"].diff()).clip(lower=0)
    _plus    = plus_dm.where(plus_dm > minus_dm, 0)
    _minus   = minus_dm.where(minus_dm > plus_dm, 0)
    atr14    = df["tr"].rolling(14).mean()
    plus_di  = 100 * (_plus.rolling(14).mean()  / atr14.replace(0, np.nan))
    minus_di = 100 * (_minus.rolling(14).mean() / atr14.replace(0, np.nan))
    dx       = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    df["ADX"] = dx.rolling(14).mean()

    bb_mid       = df["Close"].rolling(20).mean()
    bb_std       = df["Close"].rolling(20).std()
    df["BB_pos"] = (df["Close"] - (bb_mid - 2*bb_std)) / (4*bb_std).replace(0, np.nan)

    if "Volume" in df.columns:
        df["vol_ma20"]  = df["Volume"].rolling(20).mean()
        df["vol_ratio"] = df["Volume"] / df["vol_ma20"].replace(0, np.nan)
    else:
        df["vol_ratio"] = 1.0

    rm = df["Close"].rolling(20).mean()
    rs = df["Close"].rolling(20).std()
    df["zscore"] = (df["Close"] - rm) / rs.replace(0, np.nan)

    df["MA200_rising"]      = (df["MA200"] > df["MA200"].shift(21)).astype(int)
    lookback                = min(LOOKBACK_52W, len(df))
    df["low_52w"]           = df["Low"].rolling(lookback).min()
    df["high_52w"]          = df["High"].rolling(lookback).max()
    df["pct_from_52w_low"]  = (df["Close"] - df["low_52w"])  / df["low_52w"]  * 100
    df["pct_from_52w_high"] = (df["Close"] - df["high_52w"]) / df["high_52w"] * 100

    df["trend_score"] = (
        (df["Close"] > df["MA150"]).astype(int) +
        (df["Close"] > df["MA200"]).astype(int) +
        (df["MA150"] > df["MA200"]).astype(int) +
        df["MA200_rising"] +
        (df["MA50"]  > df["MA150"]).astype(int) +
        (df["MA50"]  > df["MA200"]).astype(int) +
        (df["Close"] > df["MA50"]).astype(int) +
        (df["pct_from_52w_low"]  >= 30).astype(int) +
        (df["pct_from_52w_high"] > -25).astype(int)
    )

    if "Volume" in df.columns:
        tp       = (df["High"] + df["Low"] + df["Close"]) / 3
        raw_mf   = tp * df["Volume"]
        pos_flow = raw_mf.where(tp > tp.shift(1), 0)
        neg_flow = raw_mf.where(tp < tp.shift(1), 0)
        mfi_r    = pos_flow.rolling(14).sum() / neg_flow.rolling(14).sum().replace(0, np.nan)
        df["MFI"] = 100 - (100 / (1 + mfi_r))
    else:
        df["MFI"] = 50.0

    l14           = df["Low"].rolling(14).min()
    h14           = df["High"].rolling(14).max()
    df["stoch_k"] = 100 * (df["Close"] - l14) / (h14 - l14).replace(0, np.nan)

    # Williams %R
    hw14             = df["High"].rolling(14).max()
    lw14             = df["Low"].rolling(14).min()
    df["williams_r"] = -100 * (hw14 - df["Close"]) / (hw14 - lw14).replace(0, np.nan)

    # Darvas Box
    df["box_top"]    = df["High"].rolling(20).max()
    df["box_bottom"] = df["Low"].rolling(20).min()
    df["box_size"]   = (df["box_top"] - df["box_bottom"]) / df["box_bottom"].replace(0, np.nan) * 100
    df["box_tight"]  = df["box_size"] < 15
    df["darvas_breakout_up"] = (
        (df["Close"] > df["box_top"].shift(1)) &
        df["box_tight"].shift(1) &
        (df["vol_ratio"] > 1.3)
    ).astype(int)

    # 52-week breakout
    df["new_52w_high"] = ((df["Close"] >= df["high_52w"] * 0.99) & (df["vol_ratio"] > 1.5)).astype(int)
    df["breakout_52w"] = ((df["Close"] > df["high_52w"].shift(1)) & (df["vol_ratio"] > 1.5)).astype(int)

    # Gap and hold
    df["gap_and_hold"] = (
        (df["Open"] > df["High"].shift(1) * 1.01) &
        (df["Close"] > df["Open"]) &
        (df["vol_ratio"] > 1.5)
    ).astype(int)

    # Livermore pivot (causal: a pivot at day t-2 is confirmed on day t, no future data)
    _h2 = df["High"].shift(2)
    _is_pivot = (
        (_h2 > df["High"].shift(3)) & (_h2 > df["High"].shift(4)) &
        (_h2 > df["High"].shift(1)) & (_h2 > df["High"])
    )
    df["pivot_high_filled"]  = _h2.where(_is_pivot).ffill()
    df["livermore_breakout"] = (df["Close"] > df["pivot_high_filled"].shift(1)).astype(int)

    df.dropna(subset=["RSI","MA20","MA50","ATR","ADX","BB_pos","MFI","stoch_k","zscore","trend_score","williams_r"], inplace=True)
    # Fill remaining NaN with 0 for boolean/breakout columns
    bool_cols = ["darvas_breakout_up","livermore_breakout","gap_and_hold","new_52w_high","breakout_52w"]
    for col in bool_cols:
        if col in df.columns:
            df[col] = df[col].fillna(0)
    return df


def compute_model_features(df):
    """OHLCV frame -> frame with every intermediate column plus the 22 MODEL_FEATURES.

    Rows still in the warm-up period (missing core indicators) are dropped.
    Rows where a ratio feature is NaN (e.g. before MA200 exists) are kept here;
    callers drop them with dropna(subset=MODEL_FEATURES) as train.py always has.
    """
    out = _prepare_features_raw(df)
    if out is None or len(out) == 0:
        return out
    for w in (20, 50, 150, 200):
        out[f"dist_MA{w}"] = out["Close"] / out[f"MA{w}"] - 1
    out["ATR_pct"] = out["ATR"] / out["Close"]
    return out


def check_feature_list(cols):
    """Fail loudly if a saved / supplied feature list is not exactly MODEL_FEATURES."""
    cols = list(cols)
    if cols != MODEL_FEATURES:
        missing = [c for c in MODEL_FEATURES if c not in cols]
        extra   = [c for c in cols if c not in MODEL_FEATURES]
        raise FeatureMismatchError(
            f"feature list mismatch: expected {len(MODEL_FEATURES)} features in fixed order; "
            f"got {len(cols)} (missing={missing}, extra={extra}, order_ok={not missing and not extra})"
        )


def latest_model_row(df):
    """OHLCV frame -> 1x22 DataFrame for the most recent bar, in MODEL_FEATURES order.

    Raises ValueError when the newest bar does not yet have every feature
    (not enough history); never fills in placeholder values.
    """
    feats = compute_model_features(df)
    if feats is None or len(feats) == 0:
        raise ValueError("not enough history to compute model features")
    row = feats[MODEL_FEATURES].iloc[[-1]].astype(float)
    if row.isna().any(axis=None) or not np.isfinite(row.values).all():
        bad = [c for c in MODEL_FEATURES if not np.isfinite(row[c].iloc[0])]
        raise ValueError(f"model features undefined for latest bar: {bad}")
    return row
