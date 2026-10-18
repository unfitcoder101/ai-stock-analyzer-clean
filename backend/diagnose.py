import os, pickle, warnings
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")

COST = 0.004
HORIZON, THRESHOLD = 10, 0.02

def report(val, prob, votes, sym_rate):
    y = val["target"].values
    base = y.mean()
    out = {}
    out["rows"], out["base_rate"] = len(val), base
    out["pooled_auc_ensemble"] = roc_auc_score(y, prob)
    out["auc_ATR_pct_baseline"] = roc_auc_score(y, val["ATR_pct"].values)
    out["auc_volatility_baseline"] = roc_auc_score(y, val["volatility"].values)
    out["auc_momentum"]    = roc_auc_score(y, val["momentum"].values)
    out["auc_trend_score"] = roc_auc_score(y, val["trend_score"].values)
    out["auc_MA20_over_MA50"] = roc_auc_score(y, (val["MA20"] / val["MA50"]).values)
    out["auc_stock_identity_only"] = roc_auc_score(y, sym_rate)
    aucs, ics = [], []
    for d, g in val.assign(prob=prob).groupby("Date"):
        if len(g) < 30 or g["target"].nunique() < 2:
            continue
        aucs.append(roc_auc_score(g["target"], g["prob"]))
        ics.append(spearmanr(g["prob"], g["fwd_return"])[0])
    out["daily_cross_sectional_auc"] = float(np.nanmean(aucs)); out["n_days"] = len(aucs)
    out["mean_daily_IC"] = float(np.nanmean(ics))
    dm = val.assign(prob=prob).groupby("Date").agg(p=("prob", "mean"), r=("fwd_return", "mean"))
    out["corr_daily_avg_prob_vs_avg_return"] = float(dm["p"].corr(dm["r"]))
    buy = votes >= 3
    out["n_buy"] = int(buy.sum()); out["buy_share"] = float(buy.mean())
    out["precision_buy"] = float(y[buy].mean()) if buy.any() else np.nan
    out["lift_vs_base"] = out["precision_buy"] / base if buy.any() else np.nan
    fr = val["fwd_return"].values
    out["avg_10d_return_all_gross"] = float(fr.mean())
    ex = (val["fwd_return"] - val.groupby("Date")["fwd_return"].transform("median")).values
    out["avg_excess_vs_daily_median_BUY"] = float(ex[buy].mean()) if buy.any() else np.nan
    out["avg_10d_return_buy_gross"] = float(fr[buy].mean()) if buy.any() else np.nan
    out["avg_10d_return_buy_net_of_cost"] = out["avg_10d_return_buy_gross"] - COST if buy.any() else np.nan
    dates = np.sort(val["Date"].unique()); blocks = [dates[i:i+10] for i in range(0, len(dates), 10)]
    rng = np.random.default_rng(0); by_date = {d: np.where(val["Date"].values == d)[0] for d in dates}
    boots = []
    for _ in range(200):
        pick = rng.integers(0, len(blocks), len(blocks))
        idx = np.concatenate([by_date[d] for b in pick for d in blocks[b]])
        if len(set(y[idx])) > 1:
            boots.append(roc_auc_score(y[idx], prob[idx]))
    out["pooled_auc_95CI"] = (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)))
    return out

def show(out):
    print("\n" + "=" * 62 + "\nHONEST CHECK on held-out window\n" + "=" * 62)
    for k, v in out.items():
        if isinstance(v, tuple):  print(f"{k:38s} {v[0]:.3f} to {v[1]:.3f}")
        elif isinstance(v, float): print(f"{k:38s} {v:.4f}")
        else:                      print(f"{k:38s} {v}")

def build_frame():
    from train import SYMBOLS, FEATURE_COLS, prepare_features, fetch_data
    cache = "data_cache.pkl"
    if os.path.exists(cache):
        return pickle.load(open(cache, "rb"))
    frames = []
    for i, s in enumerate(SYMBOLS):
        df = fetch_data(s)
        if df is None: continue
        df = prepare_features(df)
        if df.empty or len(df) < 100: continue
        frames.append(df.assign(sym_id=i, Date=df.index))
        print(f"[{i+1}/{len(SYMBOLS)}] {s}", end="\r")
    d = pd.concat(frames, ignore_index=True)
    d["Close"] = d["Close"].astype(float)
    d["fwd_return"] = d.groupby("sym_id")["Close"].shift(-HORIZON) / d["Close"] - 1
    d["target"] = (d["fwd_return"] >= THRESHOLD).astype(int)
    d = d.dropna(subset=["fwd_return"] + FEATURE_COLS)
    pickle.dump(d, open(cache, "wb"))
    return d

if __name__ == "__main__":
    import joblib
    from train import FEATURE_COLS
    df = build_frame()
    df["target"] = (df.groupby("Date")["fwd_return"].rank(pct=True) >= 0.70).astype(int)
    cutoff = df["Date"].max() - pd.Timedelta(days=183)
    purge_edge = cutoff - pd.Timedelta(days=14)
    tr, val = df[df["Date"] < purge_edge], df[df["Date"] >= cutoff].reset_index(drop=True)
    scaler = joblib.load("scaler.pkl")
    models = [joblib.load(f"{n}.pkl") for n in ("dt", "rf", "lr", "xgb", "gb")]
    X = scaler.transform(val[FEATURE_COLS].values)
    votes = sum(m.predict(X) for m in models)
    prob = np.mean([m.predict_proba(X)[:, 1] for m in models], axis=0)
    sym_rate = val["sym_id"].map(tr.groupby("sym_id")["target"].mean()).fillna(tr["target"].mean()).values
    show(report(val, prob, votes, sym_rate))
