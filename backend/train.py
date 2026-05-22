"""
StockSignal — Offline Training Script
Run this on your Mac when you want to retrain models.
Render just loads the saved .pkl files — no retraining on server.

Usage:
    cd backend
    python3 train.py

After running:
    git add *.pkl
    git commit -m "retrained models on 120 symbols 2yr data"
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
from sklearn.metrics import accuracy_score, classification_report
from xgboost import XGBClassifier
import shap
import warnings
warnings.filterwarnings("ignore")

# ── 120 symbols — diversified across sectors and markets ──────────────────────
SYMBOLS = [
    # US MEGA CAP TECH
    "AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "AMD", "INTC",
    "ORCL", "ADBE", "CRM", "PYPL", "UBER", "NFLX", "TSLA", "QCOM",
    "TXN", "MU", "AMAT", "CSCO",

    # US FINANCE
    "JPM", "GS", "BAC", "MS", "WFC", "C", "BLK", "AXP", "V", "MA",

    # US HEALTHCARE
    "JNJ", "PFE", "UNH", "ABBV", "MRK", "LLY", "BMY", "AMGN", "GILD",

    # US CONSUMER
    "WMT", "TGT", "COST", "HD", "MCD", "SBUX", "NKE", "DIS", "KO",
    "PEP", "PG", "CL",

    # US ENERGY + INDUSTRIAL
    "XOM", "CVX", "COP", "BA", "CAT", "GE", "MMM", "HON", "LMT",

    # INDIA NIFTY 50 — LARGE CAP
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS",
    "HINDUNILVR.NS", "ITC.NS", "SBIN.NS", "BHARTIARTL.NS", "KOTAKBANK.NS",
    "LT.NS", "AXISBANK.NS", "MARUTI.NS", "BAJFINANCE.NS", "TITAN.NS",
    "ASIANPAINT.NS", "WIPRO.NS", "HCLTECH.NS", "SUNPHARMA.NS", "ONGC.NS",
    "NTPC.NS", "POWERGRID.NS", "TATAMOTORS.NS", "TATASTEEL.NS",
    "ADANIENT.NS", "ADANIPORTS.NS", "JSWSTEEL.NS", "ULTRACEMCO.NS",
    "NESTLEIND.NS", "DRREDDY.NS",

    # INDIA MID CAP — adds more market condition diversity
    "BAJAJFINSV.NS", "DIVISLAB.NS", "CIPLA.NS", "TECHM.NS",
    "GRASIM.NS", "HEROMOTOCO.NS", "EICHERMOT.NS", "BRITANNIA.NS",
    "HAVELLS.NS", "PIDILITIND.NS", "DABUR.NS", "MARICO.NS",
    "BERGEPAINT.NS", "MUTHOOTFIN.NS", "CHOLAFIN.NS",

   # GLOBAL DIVERSIFICATION
    "BABA", "TSM", "SHOP", "SAP", "NVO",
    "ASML", "LVMH.PA", "NVO", "SONY",

    # MORE US MID CAP
    "SQ", "ROKU", "SNAP", "SPOT", "HOOD",
    "PLTR", "COIN", "RBLX", "U", "DKNG",
    "CRWD", "ZS", "OKTA", "DDOG", "NET",
    "SNOW", "MDB", "CFLT", "GTLB",

    # MORE INDIA — NIFTY MIDCAP
    "PERSISTENT.NS", "COFORGE.NS", "LTIM.NS",
    "MPHASIS.NS", "ZOMATO.NS", "NYKAA.NS",
    "POLICYBZR.NS", "PAYTM.NS", "DELHIVERY.NS",
    "IRCTC.NS", "RAILTEL.NS", "RVNL.NS",
    "SUZLON.NS", "INDIGRID.NS", "RECLTD.NS",
    "PFC.NS", "IRFC.NS", "HUDCO.NS",
    "CANBK.NS", "BANKBARODA.NS", "UNIONBANK.NS",
    "IDEA.NS", "TATACOMM.NS", "HFCL.NS",

]

def prepare_features(df):
    """Same feature engineering as main.py — must stay in sync."""
    if df is None or df.empty or "Close" not in df.columns:
        return pd.DataFrame()
    df = df.copy()

    # Fix MultiIndex if present
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.loc[:, ~df.columns.duplicated()]

    df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
    df.dropna(subset=["Close"], inplace=True)

    # Basic indicators
    df["MA20"]  = df["Close"].rolling(20).mean()
    df["MA50"]  = df["Close"].rolling(50).mean()
    df["MA150"] = df["Close"].rolling(150).mean()
    df["MA200"] = df["Close"].rolling(200).mean()

    delta = df["Close"].diff()
    gain  = delta.clip(lower=0).rolling(14).mean()
    loss  = (-delta.clip(upper=0)).rolling(14).mean()
    df["RSI"]        = 100 - (100 / (1 + gain / loss))
    df["volatility"] = df["Close"].pct_change().rolling(10).std()
    df["momentum"]   = df["Close"].pct_change(10)
    df["momentum_short"] = df["Close"].pct_change(3)

    # ATR
    df["high_low"]   = df["High"] - df["Low"]
    df["high_close"] = abs(df["High"] - df["Close"].shift())
    df["low_close"]  = abs(df["Low"]  - df["Close"].shift())
    df["tr"]         = df[["high_low","high_close","low_close"]].max(axis=1)
    df["ATR"]        = df["tr"].rolling(14).mean()

    # ADX
    plus_dm  = df["High"].diff().clip(lower=0)
    minus_dm = (-df["Low"].diff()).clip(lower=0)
    _plus    = plus_dm.where(plus_dm > minus_dm, 0)
    _minus   = minus_dm.where(minus_dm > plus_dm, 0)
    atr14    = df["tr"].rolling(14).mean()
    plus_di  = 100 * (_plus.rolling(14).mean()  / atr14.replace(0, np.nan))
    minus_di = 100 * (_minus.rolling(14).mean() / atr14.replace(0, np.nan))
    dx       = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    df["ADX"] = dx.rolling(14).mean()

    # Bollinger Bands
    bb_mid         = df["Close"].rolling(20).mean()
    bb_std         = df["Close"].rolling(20).std()
    df["BB_pos"]   = (df["Close"] - (bb_mid - 2*bb_std)) / (4*bb_std).replace(0, np.nan)

    # Volume
    if "Volume" in df.columns:
        df["vol_ma20"]  = df["Volume"].rolling(20).mean()
        df["vol_ratio"] = df["Volume"] / df["vol_ma20"].replace(0, np.nan)
    else:
        df["vol_ratio"] = 1.0

    # Z-Score
    rm = df["Close"].rolling(20).mean()
    rs = df["Close"].rolling(20).std()
    df["zscore"] = (df["Close"] - rm) / rs.replace(0, np.nan)

    # Minervini Trend Score (0-9)
    df["MA200_rising"]       = (df["MA200"] > df["MA200"].shift(21)).astype(int)
    df["low_52w"]            = df["Low"].rolling(252).min()
    df["pct_from_52w_low"]   = (df["Close"] - df["low_52w"]) / df["low_52w"] * 100
    df["high_52w"]           = df["High"].rolling(252).max()
    df["pct_from_52w_high"]  = (df["Close"] - df["high_52w"]) / df["high_52w"] * 100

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

    # MFI
    if "Volume" in df.columns:
        tp       = (df["High"] + df["Low"] + df["Close"]) / 3
        raw_mf   = tp * df["Volume"]
        pos_flow = raw_mf.where(tp > tp.shift(1), 0)
        neg_flow = raw_mf.where(tp < tp.shift(1), 0)
        mfi_r    = pos_flow.rolling(14).sum() / neg_flow.rolling(14).sum().replace(0, np.nan)
        df["MFI"] = 100 - (100 / (1 + mfi_r))
    else:
        df["MFI"] = 50.0

    # Stochastic
    l14        = df["Low"].rolling(14).min()
    h14        = df["High"].rolling(14).max()
    df["stoch_k"] = 100 * (df["Close"] - l14) / (h14 - l14).replace(0, np.nan)

    highest_14w = df["High"].rolling(14).max()
    lowest_14w  = df["Low"].rolling(14).min()
    df["williams_r"] = -100 * (highest_14w - df["Close"]) / (highest_14w - lowest_14w).replace(0, np.nan)
    df["box_top"]    = df["High"].rolling(20).max()
    df["box_bottom"] = df["Low"].rolling(20).min()
    df["box_size"]   = (df["box_top"] - df["box_bottom"]) / df["box_bottom"] * 100
    df["box_tight"]  = df["box_size"] < 15
    df["darvas_breakout_up"] = (
        (df["Close"] > df["box_top"].shift(1)) &
        df["box_tight"].shift(1) &
        (df["vol_ratio"] > 1.3)
    )
    lookback2 = min(252, len(df))
    df["high_52w2"]    = df["High"].rolling(lookback2).max()
    df["new_52w_high"] = (df["Close"] >= df["high_52w2"] * 0.99) & (df["vol_ratio"] > 1.5)
    df["breakout_52w"] = (df["Close"] > df["high_52w2"].shift(1)) & (df["vol_ratio"] > 1.5)
    df["gap_and_hold"] = (
        (df["Open"] > df["High"].shift(1) * 1.01) &
        (df["Close"] > df["Open"]) &
        (df["vol_ratio"] > 1.5)
    )
    df["pivot_high"] = df["High"].where(
        (df["High"] > df["High"].shift(1)) &
        (df["High"] > df["High"].shift(2)) &
        (df["High"] > df["High"].shift(-1)) &
        (df["High"] > df["High"].shift(-2)), np.nan
    )
    df["pivot_high_filled"]  = df["pivot_high"].ffill()
    df["livermore_breakout"] = df["Close"] > df["pivot_high_filled"].shift(1)

    df.dropna(inplace=True)
    return df


# ── Feature columns used for training ─────────────────────────────────────────
FEATURE_COLS = [
    "RSI", "MA20", "MA50", "MA150", "MA200",
    "momentum", "momentum_short", "volatility",
    "ATR", "ADX", "BB_pos", "vol_ratio", "zscore",
    "trend_score", "MFI", "stoch_k",
    "williams_r", "darvas_breakout_up", "livermore_breakout",
    "gap_and_hold", "new_52w_high", "breakout_52w"
]


def fetch_data(symbol, period="2y"):
    """Fetch OHLCV data for a symbol."""
    import time, random
    time.sleep(random.uniform(0.2, 0.5))  # be gentle with yfinance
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
    print("StockSignal — Training on 120 symbols, 2 years data")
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
        if df.empty or len(df) < 100:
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

    # ── Combine and create labels ──────────────────────────────────────
    df_all = pd.concat(all_data, ignore_index=True)
    df_all["Close"]  = df_all["Close"].astype(float)
    # Predict 2%+ gain in next 5 days — more meaningful for swing trading
    df_all["target"] = (df_all["Close"].shift(-5) > df_all["Close"] * 1.02).astype(int)
    df_all.dropna(subset=["target"] + FEATURE_COLS, inplace=True)

    print(f"\nTotal training rows: {len(df_all):,}")
    print(f"Class balance: {df_all['target'].value_counts().to_dict()}")

    X = df_all[FEATURE_COLS].values
    y = df_all["target"].values

    # ── Scale features ────────────────────────────────────────────────
    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # ── Train/validation split (last 10% as validation) ───────────────
    split    = int(len(X_scaled) * 0.9)
    X_train, X_val = X_scaled[:split], X_scaled[split:]
    y_train, y_val = y[:split], y[split:]

    print(f"\nTraining rows: {len(X_train):,} | Validation rows: {len(X_val):,}")
    print("\nTraining models...")

    # ── Models ────────────────────────────────────────────────────────
    dt_model = DecisionTreeClassifier(
        max_depth=6, min_samples_split=50,
        min_samples_leaf=20, random_state=42
    )
    rf_model = RandomForestClassifier(
        n_estimators=200, max_depth=8,
        min_samples_split=30, min_samples_leaf=10,
        random_state=42, n_jobs=-1
    )
    lr_model = LogisticRegression(
        max_iter=2000, C=0.5,
        random_state=42, n_jobs=-1
    )
    xgb_model = XGBClassifier(
        n_estimators=300, max_depth=6,
        learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, min_child_weight=10,
        eval_metric="logloss", random_state=42,
        verbosity=0, n_jobs=-1
    )
    gb_model = GradientBoostingClassifier(
        n_estimators=200, max_depth=4,
        learning_rate=0.05, subsample=0.8,
        random_state=42
    )

    models = {
        "Decision Tree": dt_model,
        "Random Forest": rf_model,
        "Logistic":      lr_model,
        "XGBoost":       xgb_model,
        "Gradient Boosting":   gb_model,
    }

    results = {}
    for name, model in models.items():
        print(f"  Training {name}...", end=" ", flush=True)
        model.fit(X_train, y_train)
        val_acc = accuracy_score(y_val, model.predict(X_val))
        results[name] = val_acc
        print(f"val accuracy: {val_acc*100:.2f}%")

    # ── SHAP explainer ────────────────────────────────────────────────
    print("  Building SHAP explainer...", end=" ", flush=True)
    explainer = shap.TreeExplainer(xgb_model)
    print("done")

    # ── Save everything ───────────────────────────────────────────────
    print("\nSaving models...")
    joblib.dump(dt_model,  "dt.pkl");     print("  dt.pkl saved")
    joblib.dump(rf_model,  "rf.pkl");     print("  rf.pkl saved")
    joblib.dump(lr_model,  "lr.pkl");     print("  lr.pkl saved")
    joblib.dump(xgb_model, "xgb.pkl");   print("  xgb.pkl saved")
    joblib.dump(scaler,    "scaler.pkl"); print("  scaler.pkl saved")
    joblib.dump(explainer, "explainer.pkl"); print("  explainer.pkl saved")
    joblib.dump(gb_model, "gb.pkl"); print("  gb.pkl saved")

    # Save feature columns so main.py knows the order
    joblib.dump(FEATURE_COLS, "feature_cols.pkl")
    print("  feature_cols.pkl saved")

    # ── Summary ───────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print(f"Symbols trained on: {len(all_data)}")
    print(f"Total rows:         {len(df_all):,}")
    print(f"Features used:      {len(FEATURE_COLS)}")
    print()
    for name, acc in results.items():
        print(f"  {name:<20} {acc*100:.2f}% val accuracy")
    print()
    print("Next steps:")
    print("  git add *.pkl")
    print('  git commit -m "retrained models — 120 symbols 2yr"')
    print("  git push")
    print()
    print("Render will load these pre-trained models in < 5 seconds")
    print("instead of retraining from scratch on every deploy.")


if __name__ == "__main__":
    main()