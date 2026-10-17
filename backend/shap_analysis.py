"""
Milestone 5 — SHAP Feature Stability Analysis
Aggregates SHAP values across all validation data.
Run: python3 shap_analysis.py
"""

import pandas as pd
import numpy as np
import joblib
import yfinance as yf
from sklearn.preprocessing import StandardScaler
import shap
import warnings
warnings.filterwarnings("ignore")

FEATURE_COLS = [
    "RSI","MA20","MA50","MA150","MA200",
    "momentum","momentum_short","volatility",
    "ATR","ADX","BB_pos","vol_ratio","zscore",
    "trend_score","MFI","stoch_k",
    "williams_r","darvas_breakout_up","livermore_breakout",
    "gap_and_hold","new_52w_high","breakout_52w"
]

SYMBOLS = [
    "RELIANCE.NS","TCS.NS","HDFCBANK.NS","INFY.NS","ICICIBANK.NS",
    "WIPRO.NS","HCLTECH.NS","SUNPHARMA.NS","ONGC.NS","NTPC.NS",
    "AAPL","MSFT","GOOGL","NVDA","META","AMZN","TSLA","V","JPM","JNJ"
]

def prepare_features(df):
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
    df["RSI"] = 100 - (100 / (1 + gain / loss))
    df["volatility"]     = df["Close"].pct_change().rolling(10).std()
    df["momentum"]       = df["Close"].pct_change(10)
    df["momentum_short"] = df["Close"].pct_change(3)
    hl = df["High"] - df["Low"]
    hc = abs(df["High"] - df["Close"].shift())
    lc = abs(df["Low"]  - df["Close"].shift())
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    df["ATR"] = tr.rolling(14).mean()
    plus_dm  = df["High"].diff().clip(lower=0)
    minus_dm = (-df["Low"].diff()).clip(lower=0)
    _plus    = plus_dm.where(plus_dm > minus_dm, 0)
    _minus   = minus_dm.where(minus_dm > plus_dm, 0)
    atr14    = tr.rolling(14).mean()
    plus_di  = 100 * (_plus.rolling(14).mean()  / atr14.replace(0, np.nan))
    minus_di = 100 * (_minus.rolling(14).mean() / atr14.replace(0, np.nan))
    dx       = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    df["ADX"] = dx.rolling(14).mean()
    bb_mid = df["Close"].rolling(20).mean()
    bb_std = df["Close"].rolling(20).std()
    df["BB_pos"] = (df["Close"] - (bb_mid - 2*bb_std)) / (4*bb_std).replace(0, np.nan)
    df["vol_ma20"]  = df["Volume"].rolling(20).mean()
    df["vol_ratio"] = df["Volume"] / df["vol_ma20"].replace(0, np.nan)
    rm = df["Close"].rolling(20).mean()
    rs = df["Close"].rolling(20).std()
    df["zscore"] = (df["Close"] - rm) / rs.replace(0, np.nan)
    df["MA200_rising"] = (df["MA200"] > df["MA200"].shift(21)).astype(int)
    lookback = min(252, len(df))
    df["low_52w"]  = df["Low"].rolling(lookback).min()
    df["high_52w"] = df["High"].rolling(lookback).max()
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
    tp = (df["High"] + df["Low"] + df["Close"]) / 3
    raw_mf   = tp * df["Volume"]
    pos_flow = raw_mf.where(tp > tp.shift(1), 0)
    neg_flow = raw_mf.where(tp < tp.shift(1), 0)
    mfi_r    = pos_flow.rolling(14).sum() / neg_flow.rolling(14).sum().replace(0, np.nan)
    df["MFI"] = 100 - (100 / (1 + mfi_r))
    l14 = df["Low"].rolling(14).min()
    h14 = df["High"].rolling(14).max()
    df["stoch_k"]   = 100 * (df["Close"] - l14) / (h14 - l14).replace(0, np.nan)
    hw14 = df["High"].rolling(14).max()
    lw14 = df["Low"].rolling(14).min()
    df["williams_r"] = -100 * (hw14 - df["Close"]) / (hw14 - lw14).replace(0, np.nan)
    df["box_top"]    = df["High"].rolling(20).max()
    df["box_bottom"] = df["Low"].rolling(20).min()
    df["box_size"]   = (df["box_top"] - df["box_bottom"]) / df["box_bottom"].replace(0, np.nan) * 100
    df["box_tight"]  = df["box_size"] < 15
    df["darvas_breakout_up"] = ((df["Close"] > df["box_top"].shift(1)) & df["box_tight"].shift(1) & (df["vol_ratio"] > 1.3)).astype(int)
    df["new_52w_high"] = ((df["Close"] >= df["high_52w"] * 0.99) & (df["vol_ratio"] > 1.5)).astype(int)
    df["breakout_52w"] = ((df["Close"] > df["high_52w"].shift(1)) & (df["vol_ratio"] > 1.5)).astype(int)
    df["gap_and_hold"] = ((df["Open"] > df["High"].shift(1) * 1.01) & (df["Close"] > df["Open"]) & (df["vol_ratio"] > 1.5)).astype(int)
    pivot_high = df["High"].where(
        (df["High"] > df["High"].shift(1)) & (df["High"] > df["High"].shift(2)) &
        (df["High"] > df["High"].shift(-1)) & (df["High"] > df["High"].shift(-2)), np.nan)
    df["pivot_high_filled"]  = pivot_high.ffill()
    df["livermore_breakout"] = (df["Close"] > df["pivot_high_filled"].shift(1)).astype(int)
    df.dropna(subset=["RSI","MA20","MA50","ATR","ADX","BB_pos","MFI","stoch_k","zscore","trend_score","williams_r"], inplace=True)
    for col in ["darvas_breakout_up","livermore_breakout","gap_and_hold","new_52w_high","breakout_52w"]:
        if col in df.columns:
            df[col] = df[col].fillna(0)
    return df

print("Loading data...")
all_data = []
for sym in SYMBOLS:
    try:
        df = yf.download(sym, period="2y", progress=False, auto_adjust=True)
        if df is None or df.empty: continue
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.loc[:, ~df.columns.duplicated()]
        df = prepare_features(df)
        if not df.empty:
            all_data.append(df)
    except:
        pass

df_all = pd.concat(all_data, ignore_index=True)
df_all["fwd_return"] = df_all.groupby(df_all.index // len(df_all) * len(df_all))["Close"].transform(
    lambda x: x.shift(-10) / x - 1) if False else df_all["Close"].pct_change(-10) * -1

# Simple forward return
df_all["fwd_return"] = df_all["Close"].shift(-10) / df_all["Close"] - 1
df_all["target"] = (df_all["fwd_return"] >= 0.02).astype(int)
df_all.dropna(subset=["target"] + FEATURE_COLS, inplace=True)

X = df_all[FEATURE_COLS].values
y = df_all["target"].values

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print(f"Computing SHAP values on {len(X_scaled):,} samples...")
xgb_model = joblib.load("xgb.pkl")
explainer  = shap.TreeExplainer(xgb_model)

# Sample 2000 rows for speed
idx = np.random.choice(len(X_scaled), min(2000, len(X_scaled)), replace=False)
shap_values = explainer.shap_values(X_scaled[idx])

mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
feature_importance = pd.DataFrame({
    "feature": FEATURE_COLS,
    "mean_abs_shap": mean_abs_shap
}).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

feature_importance["rank"] = range(1, len(feature_importance) + 1)
feature_importance.to_csv("shap_importance.csv", index=False)

print("\n" + "="*45)
print("SHAP FEATURE IMPORTANCE (Top 22)")
print("="*45)
for _, row in feature_importance.iterrows():
    bar = "█" * int(row["mean_abs_shap"] * 500)
    print(f"  {row['rank']:2d}. {row['feature']:<22} {row['mean_abs_shap']:.4f}  {bar}")

print(f"\n  Saved → shap_importance.csv")
print(f"\n  Top 5 features driving predictions:")
for _, row in feature_importance.head(5).iterrows():
    print(f"    {row['rank']}. {row['feature']}")
print(f"\n  Bottom 5 (potential noise):")
for _, row in feature_importance.tail(5).iterrows():
    print(f"    {row['rank']}. {row['feature']}")
