"""
StockSignal — Offline Training Script
Run this on your Mac when you want to retrain models.

Usage:
    cd backend
    python3 train.py

After running:
    git add *.pkl
    git commit -m "retrained models"
    git push
"""

import pandas as pd
import numpy as np
import joblib
import yfinance as yf
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier
import shap
import warnings
warnings.filterwarnings("ignore")

SYMBOLS = [
    "AAPL","MSFT","GOOGL","AMZN","META","NVDA","AMD","INTC",
    "ORCL","ADBE","CRM","PYPL","UBER","NFLX","TSLA","QCOM",
    "TXN","MU","AMAT","CSCO",
    "JPM","GS","BAC","MS","WFC","C","BLK","AXP","V","MA",
    "JNJ","PFE","UNH","ABBV","MRK","LLY","BMY","AMGN","GILD",
    "WMT","TGT","COST","HD","MCD","SBUX","NKE","DIS","KO","PEP","PG","CL",
    "XOM","CVX","COP","BA","CAT","GE","MMM","HON","LMT",
    "RELIANCE.NS","TCS.NS","HDFCBANK.NS","INFY.NS","ICICIBANK.NS",
    "HINDUNILVR.NS","ITC.NS","SBIN.NS","BHARTIARTL.NS","KOTAKBANK.NS",
    "LT.NS","AXISBANK.NS","MARUTI.NS","BAJFINANCE.NS","TITAN.NS",
    "ASIANPAINT.NS","WIPRO.NS","HCLTECH.NS","SUNPHARMA.NS","ONGC.NS",
    "NTPC.NS","POWERGRID.NS","TATASTEEL.NS","ADANIENT.NS","ADANIPORTS.NS",
    "JSWSTEEL.NS","ULTRACEMCO.NS","NESTLEIND.NS","DRREDDY.NS",
    "BAJAJFINSV.NS","DIVISLAB.NS","CIPLA.NS","TECHM.NS",
    "GRASIM.NS","HEROMOTOCO.NS","EICHERMOT.NS","BRITANNIA.NS",
    "HAVELLS.NS","PIDILITIND.NS","DABUR.NS","MARICO.NS",
    "BERGEPAINT.NS","MUTHOOTFIN.NS","CHOLAFIN.NS",
    "BABA","TSM","SHOP","SAP","NVO","ASML","SONY",
    "ROKU","SNAP","SPOT","HOOD","PLTR","COIN","RBLX","DKNG",
    "CRWD","ZS","OKTA","DDOG","NET","SNOW","MDB","GTLB",
    "PERSISTENT.NS","COFORGE.NS","MPHASIS.NS","NYKAA.NS",
    "POLICYBZR.NS","PAYTM.NS","DELHIVERY.NS","IRCTC.NS","RAILTEL.NS",
    "RVNL.NS","SUZLON.NS","RECLTD.NS","PFC.NS","IRFC.NS","HUDCO.NS",
    "CANBK.NS","BANKBARODA.NS","UNIONBANK.NS","TATACOMM.NS","HFCL.NS",
]

FEATURE_COLS = [
    "RSI","MA20","MA50","MA150","MA200",
    "momentum","momentum_short","volatility",
    "ATR","ADX","BB_pos","vol_ratio","zscore",
    "trend_score","MFI","stoch_k",
    "williams_r","darvas_breakout_up","livermore_breakout",
    "gap_and_hold","new_52w_high","breakout_52w"
]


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
    lookback                = min(252, len(df))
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


def prepare_features(df):
    out = _prepare_features_raw(df)
    if out is None or len(out) == 0:
        return out
    for w in (20, 50, 150, 200):
        out[f"dist_MA{w}"] = out["Close"] / out[f"MA{w}"] - 1
    out["ATR_pct"] = out["ATR"] / out["Close"]
    return out


_RATIO = {"MA20": "dist_MA20", "MA50": "dist_MA50", "MA150": "dist_MA150", "MA200": "dist_MA200", "ATR": "ATR_pct"}
FEATURE_COLS = [_RATIO.get(c, c) for c in FEATURE_COLS]


def fetch_data(symbol, period="10y"):
    import time, random
    time.sleep(random.uniform(0.2, 0.5))
    try:
        df = yf.download(symbol, period=period, progress=False, auto_adjust=True)
        if df is None or df.empty:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.loc[:, ~df.columns.duplicated()]
        return df
    except Exception as e:
        print(f"    fetch error: {e}")
        return None


def main():
    print("=" * 60)
    print("StockSignal — Training on symbols, 2 years data")
    print("=" * 60)

    all_data = []
    failed   = []

    for i, symbol in enumerate(SYMBOLS):
        print(f"[{i+1:3d}/{len(SYMBOLS)}] {symbol:<20}", end=" ")
        df = fetch_data(symbol)
        if df is None:
            print("SKIP — no data")
            failed.append(symbol)
            continue
        df = prepare_features(df)
        if df.empty or len(df) < 50:
            print(f"SKIP — only {len(df)} rows after features")
            failed.append(symbol)
            continue
        all_data.append(df)
        print(f"OK — {len(df)} rows")

    print(f"\nLoaded: {len(all_data)} symbols | Failed: {len(failed)}")
    if failed:
        print(f"Failed: {failed}")
    if not all_data:
        print("No data. Exiting.")
        return

    df_all = pd.concat([d.assign(sym_id=i, Date=d.index) for i, d in enumerate(all_data)], ignore_index=True)
    df_all["Close"] = df_all["Close"].astype(float)

    # Fixed-horizon forward close return (research-grade target)
    # Ref: Gu, Kelly, Xiu (2020) Empirical Asset Pricing via Machine Learning
    HORIZON = 10  # trading days
    THRESHOLD = 0.02  # 2% forward close return
    df_all["fwd_return"] = df_all.groupby("sym_id")["Close"].shift(-HORIZON) / df_all["Close"] - 1
    # Label: stock finishes in the TOP 30% of all stocks that day (cancels market timing and plain volatility)
    df_all["xs_rank"] = df_all.groupby("Date")["fwd_return"].rank(pct=True)
    df_all["target"] = (df_all["xs_rank"] >= 0.70).astype(int)

    df_all.dropna(subset=["target", "fwd_return"] + FEATURE_COLS, inplace=True)

    print(f"\nTotal training rows: {len(df_all):,}")
    print(f"Class balance: {df_all['target'].value_counts().to_dict()}")

    # Time-based split: last ~6 months = validation, 14-day purge gap before it
    cutoff     = df_all["Date"].max() - pd.Timedelta(days=183)
    purge_edge = cutoff - pd.Timedelta(days=14)
    train_mask = (df_all["Date"] < purge_edge).values
    val_mask   = (df_all["Date"] >= cutoff).values
    X_raw      = df_all[FEATURE_COLS].values
    y          = df_all["target"].values
    scaler     = StandardScaler().fit(X_raw[train_mask])
    X_train, y_train = scaler.transform(X_raw[train_mask]), y[train_mask]
    X_val,   y_val   = scaler.transform(X_raw[val_mask]),   y[val_mask]

    print(f"\nTraining rows: {len(X_train):,} | Validation rows: {len(X_val):,}")
    from sklearn.metrics import roc_auc_score
    SPW = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
    print(f"Train BUY-rate: {y_train.mean()*100:.1f}% | Val BUY-rate (base rate): {y_val.mean()*100:.1f}% | scale_pos_weight: {SPW:.2f}")
    print("\nTraining models...")

    dt_model = DecisionTreeClassifier(
        max_depth=6, min_samples_split=50,
        min_samples_leaf=20, random_state=42,
        class_weight="balanced"
    )
    rf_model = RandomForestClassifier(
        n_estimators=200, max_depth=8,
        min_samples_split=30, min_samples_leaf=10,
        random_state=42, n_jobs=-1,
        class_weight="balanced"
    )
    lr_model = LogisticRegression(
        max_iter=2000, C=0.5, random_state=42, n_jobs=-1,
        class_weight="balanced"
    )
    xgb_model = XGBClassifier(
        n_estimators=300, max_depth=6,
        learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, min_child_weight=10,
        eval_metric="logloss", random_state=42,
        verbosity=0, n_jobs=-1,
        scale_pos_weight=SPW
    )
    gb_model = GradientBoostingClassifier(
        n_estimators=200, max_depth=4,
        learning_rate=0.05, subsample=0.8,
        random_state=42
    )

    models = {
        "Decision Tree":     dt_model,
        "Random Forest":     rf_model,
        "Logistic":          lr_model,
        "XGBoost":           xgb_model,
        "Gradient Boosting": gb_model,
    }

    results = {}
    sample_weights = np.where(y_train == 1, SPW, 1.0)
    for name, model in models.items():
        print(f"  Training {name}...", end=" ", flush=True)
        if name == "Gradient Boosting":
            model.fit(X_train, y_train, sample_weight=sample_weights)
        else:
            model.fit(X_train, y_train)
        val_pred = model.predict(X_val)
        val_acc  = accuracy_score(y_val, val_pred)
        val_auc  = roc_auc_score(y_val, model.predict_proba(X_val)[:, 1])
        results[name] = val_acc
        print(f"acc {val_acc*100:.1f}% | AUC {val_auc:.3f} | says BUY on {val_pred.mean()*100:.1f}% (base rate {y_val.mean()*100:.1f}%)")

    print("  Building SHAP explainer...", end=" ", flush=True)
    explainer = shap.TreeExplainer(xgb_model)
    print("done")

    print("\nSaving models...")
    joblib.dump(dt_model,   "dt.pkl");          print("  dt.pkl saved")
    joblib.dump(rf_model,   "rf.pkl");          print("  rf.pkl saved")
    joblib.dump(lr_model,   "lr.pkl");          print("  lr.pkl saved")
    joblib.dump(xgb_model,  "xgb.pkl");         print("  xgb.pkl saved")
    joblib.dump(gb_model,   "gb.pkl");          print("  gb.pkl saved")
    joblib.dump(scaler,     "scaler.pkl");      print("  scaler.pkl saved")
    joblib.dump(explainer,  "explainer.pkl");   print("  explainer.pkl saved")
    joblib.dump(FEATURE_COLS,"feature_cols.pkl");print("  feature_cols.pkl saved")

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print(f"Symbols: {len(all_data)} | Rows: {len(df_all):,} | Features: {len(FEATURE_COLS)}")
    print()
    for name, acc in results.items():
        print(f"  {name:<20} {acc*100:.2f}%")
    print()
    print("Next: git add *.pkl && git commit -m 'retrain' && git push")


if __name__ == "__main__":
    main()

# TODO (Milestone 1 — Research Upgrade):
# Current target uses future_max over calendar days — too optimistic.
# Fix: switch to 10-trading-day forward close return >= 2%
# Ref: Gu, Kelly, Xiu (2020) "Empirical Asset Pricing via Machine Learning"
# df["target"] = (df["Close"].shift(-10) / df["Close"] - 1 >= 0.02).astype(int)
