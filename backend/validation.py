"""
Milestone 2 — Walk-Forward Validation
Expanding window, 4 folds, 10-day purge between train and test.
Run: python3 validation.py
"""

import pandas as pd
import numpy as np
import joblib
import yfinance as yf
from sklearn.metrics import f1_score, roc_auc_score, precision_score, recall_score
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore")

# ── CONFIG ──────────────────────────────────────────────────────
SYMBOLS = [
    "RELIANCE.NS","TCS.NS","HDFCBANK.NS","INFY.NS","ICICIBANK.NS",
    "HINDUNILVR.NS","ITC.NS","SBIN.NS","BHARTIARTL.NS","KOTAKBANK.NS",
    "LT.NS","AXISBANK.NS","MARUTI.NS","BAJFINANCE.NS","TITAN.NS",
    "WIPRO.NS","HCLTECH.NS","SUNPHARMA.NS","ONGC.NS","NTPC.NS",
    "AAPL","MSFT","GOOGL","NVDA","META","AMZN","TSLA","V","JPM","JNJ"
]

FEATURE_COLS = [
    "RSI","MA20","MA50","MA150","MA200",
    "momentum","momentum_short","volatility",
    "ATR","ADX","BB_pos","vol_ratio","zscore",
    "trend_score","MFI","stoch_k",
    "williams_r","darvas_breakout_up","livermore_breakout",
    "gap_and_hold","new_52w_high","breakout_52w"
]

HORIZON    = 10    # trading days
THRESHOLD  = 0.02  # 2% forward return
PURGE_DAYS = 10    # gap between train end and test start
FOLDS      = 4

# ── FEATURE ENGINEERING ─────────────────────────────────────────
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

    hl  = df["High"] - df["Low"]
    hc  = abs(df["High"] - df["Close"].shift())
    lc  = abs(df["Low"]  - df["Close"].shift())
    tr  = pd.concat([hl, hc, lc], axis=1).max(axis=1)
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

    bb_mid       = df["Close"].rolling(20).mean()
    bb_std       = df["Close"].rolling(20).std()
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

    tp     = (df["High"] + df["Low"] + df["Close"]) / 3
    raw_mf = tp * df["Volume"]
    pos_flow = raw_mf.where(tp > tp.shift(1), 0)
    neg_flow = raw_mf.where(tp < tp.shift(1), 0)
    mfi_r    = pos_flow.rolling(14).sum() / neg_flow.rolling(14).sum().replace(0, np.nan)
    df["MFI"] = 100 - (100 / (1 + mfi_r))

    l14 = df["Low"].rolling(14).min()
    h14 = df["High"].rolling(14).max()
    df["stoch_k"] = 100 * (df["Close"] - l14) / (h14 - l14).replace(0, np.nan)

    hw14 = df["High"].rolling(14).max()
    lw14 = df["Low"].rolling(14).min()
    df["williams_r"] = -100 * (hw14 - df["Close"]) / (hw14 - lw14).replace(0, np.nan)

    df["box_top"]    = df["High"].rolling(20).max()
    df["box_bottom"] = df["Low"].rolling(20).min()
    df["box_size"]   = (df["box_top"] - df["box_bottom"]) / df["box_bottom"].replace(0, np.nan) * 100
    df["box_tight"]  = df["box_size"] < 15
    df["darvas_breakout_up"] = (
        (df["Close"] > df["box_top"].shift(1)) &
        df["box_tight"].shift(1) &
        (df["vol_ratio"] > 1.3)
    ).astype(int)

    df["new_52w_high"] = ((df["Close"] >= df["high_52w"] * 0.99) & (df["vol_ratio"] > 1.5)).astype(int)
    df["breakout_52w"] = ((df["Close"] > df["high_52w"].shift(1)) & (df["vol_ratio"] > 1.5)).astype(int)

    df["gap_and_hold"] = (
        (df["Open"] > df["High"].shift(1) * 1.01) &
        (df["Close"] > df["Open"]) &
        (df["vol_ratio"] > 1.5)
    ).astype(int)

    pivot_high = df["High"].where(
        (df["High"] > df["High"].shift(1)) & (df["High"] > df["High"].shift(2)) &
        (df["High"] > df["High"].shift(-1)) & (df["High"] > df["High"].shift(-2)), np.nan
    )
    df["pivot_high_filled"]  = pivot_high.ffill()
    df["livermore_breakout"] = (df["Close"] > df["pivot_high_filled"].shift(1)).astype(int)

    df.dropna(subset=["RSI","MA20","MA50","ATR","ADX","BB_pos","MFI","stoch_k","zscore","trend_score","williams_r"], inplace=True)
    for col in ["darvas_breakout_up","livermore_breakout","gap_and_hold","new_52w_high","breakout_52w"]:
        if col in df.columns:
            df[col] = df[col].fillna(0)
    return df

# ── FETCH DATA ───────────────────────────────────────────────────
def fetch_all():
    print("Fetching data for walk-forward validation...")
    all_data = []
    for i, sym in enumerate(SYMBOLS):
        try:
            df = yf.download(sym, period="2y", progress=False, auto_adjust=True)
            if df is None or df.empty: continue
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df = df.loc[:, ~df.columns.duplicated()]
            df = prepare_features(df)
            if df.empty or len(df) < 100: continue
            df["symbol"] = sym
            df["date"]   = df.index
            df.reset_index(drop=True, inplace=True)
            all_data.append(df)
            print(f"  [{i+1}/{len(SYMBOLS)}] {sym} — {len(df)} rows")
        except Exception as e:
            print(f"  [{i+1}/{len(SYMBOLS)}] {sym} — SKIP ({e})")
    return all_data

# ── WALK-FORWARD ─────────────────────────────────────────────────
def walk_forward(all_data):
    # Combine all symbols
    df_all = pd.concat(all_data, ignore_index=True)
    df_all["date"] = pd.to_datetime(df_all["date"])

    # Fixed-horizon target
    df_all = df_all.sort_values(["symbol","date"]).reset_index(drop=True)
    df_all["fwd_return"] = df_all.groupby("symbol")["Close"].transform(
        lambda x: x.shift(-HORIZON) / x - 1
    )
    df_all["target"] = (df_all["fwd_return"] >= THRESHOLD).astype(int)
    df_all.dropna(subset=["target","fwd_return"] + FEATURE_COLS, inplace=True)

    # Define fold boundaries by date
    min_date = df_all["date"].min()
    max_date = df_all["date"].max()
    total_days = (max_date - min_date).days
    fold_size  = total_days // (FOLDS + 1)

    results = []
    print(f"\n{'='*55}")
    print(f"WALK-FORWARD VALIDATION — {FOLDS} FOLDS")
    print(f"{'='*55}")

    for fold in range(1, FOLDS + 1):
        train_end = min_date + pd.Timedelta(days=fold * fold_size)
        test_start = train_end + pd.Timedelta(days=PURGE_DAYS)
        test_end   = train_end + pd.Timedelta(days=fold_size)

        train = df_all[df_all["date"] <  train_end]
        test  = df_all[(df_all["date"] >= test_start) & (df_all["date"] < test_end)]

        if len(train) < 500 or len(test) < 50:
            print(f"Fold {fold}: insufficient data — skip")
            continue

        X_train = train[FEATURE_COLS].values
        y_train = train["target"].values
        X_test  = test[FEATURE_COLS].values
        y_test  = test["target"].values

        # Fit scaler on train only
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s  = scaler.transform(X_test)

        # Load trained models
        models = {
            "dt":  joblib.load("dt.pkl"),
            "rf":  joblib.load("rf.pkl"),
            "lr":  joblib.load("lr.pkl"),
            "xgb": joblib.load("xgb.pkl"),
            "gb":  joblib.load("gb.pkl"),
        }

        # Ensemble vote
        votes = np.zeros(len(X_test_s))
        for name, model in models.items():
            votes += model.predict(X_test_s)
        y_pred = (votes >= 3).astype(int)  # majority

        # Metrics
        f1   = f1_score(y_test, y_pred, zero_division=0)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec  = recall_score(y_test, y_pred, zero_division=0)
        try:
            auc = roc_auc_score(y_test, votes / 5)
        except:
            auc = 0.0

        # Baseline: majority class (always predict 0)
        baseline_pred = np.zeros(len(y_test))
        b_f1 = f1_score(y_test, baseline_pred, zero_division=0)

        # Baseline: momentum (20-day return > 0 = BUY)
        mom_pred = (test["momentum"].values > 0).astype(int)
        m_f1 = f1_score(y_test, mom_pred, zero_division=0)

        print(f"\nFold {fold}: train={len(train):,} rows | test={len(test):,} rows")
        print(f"  Train end:  {train_end.date()} | Test: {test_start.date()} → {test_end.date()}")
        print(f"  ML Ensemble — F1: {f1:.3f} | Precision: {prec:.3f} | Recall: {rec:.3f} | AUC: {auc:.3f}")
        print(f"  Baseline (majority class) — F1: {b_f1:.3f}")
        print(f"  Baseline (momentum)       — F1: {m_f1:.3f}")
        print(f"  ML vs majority: {'✅ BETTER' if f1 > b_f1 else '❌ WORSE'}")
        print(f"  ML vs momentum: {'✅ BETTER' if f1 > m_f1 else '❌ WORSE'}")

        results.append({
            "fold": fold,
            "train_rows": len(train),
            "test_rows": len(test),
            "f1": round(f1, 3),
            "precision": round(prec, 3),
            "recall": round(rec, 3),
            "auc": round(auc, 3),
            "baseline_majority_f1": round(b_f1, 3),
            "baseline_momentum_f1": round(m_f1, 3),
        })

    print(f"\n{'='*55}")
    print("SUMMARY")
    print(f"{'='*55}")
    if results:
        avg_f1  = np.mean([r["f1"] for r in results])
        avg_auc = np.mean([r["auc"] for r in results])
        avg_b   = np.mean([r["baseline_majority_f1"] for r in results])
        avg_m   = np.mean([r["baseline_momentum_f1"] for r in results])
        print(f"  Avg ML F1:              {avg_f1:.3f}")
        print(f"  Avg Majority Baseline:  {avg_b:.3f}")
        print(f"  Avg Momentum Baseline:  {avg_m:.3f}")
        print(f"  Avg AUC-ROC:            {avg_auc:.3f}")
        print(f"\n  Verdict: ML {'BEATS' if avg_f1 > avg_m else 'DOES NOT BEAT'} momentum baseline")

    # Save results
    pd.DataFrame(results).to_csv("walk_forward_results.csv", index=False)
    print("\n  Results saved → walk_forward_results.csv")
    return results

# ── MAIN ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    all_data = fetch_all()
    walk_forward(all_data)
