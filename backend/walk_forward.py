import pickle, warnings
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier
warnings.filterwarnings("ignore")

COST = 0.004

def make_models(spw):
    return [
        DecisionTreeClassifier(max_depth=6, min_samples_leaf=50, class_weight="balanced", random_state=42),
        RandomForestClassifier(n_estimators=100, max_depth=8, min_samples_leaf=30, class_weight="balanced", random_state=42, n_jobs=-1),
        LogisticRegression(max_iter=2000, C=0.5, class_weight="balanced"),
        XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                      min_child_weight=10, scale_pos_weight=spw, eval_metric="logloss", random_state=42, verbosity=0, n_jobs=-1),
    ]

def top30_excess(val, score):
    v = val.assign(s=score)
    v["rk"] = v.groupby("Date")["s"].rank(pct=True)
    v["ex"] = v["fwd_return"] - v.groupby("Date")["fwd_return"].transform("median")
    return float(v.loc[v["rk"] >= 0.70, "ex"].mean())

def run(df, feature_cols, years):
    rows = []
    for Y in years:
        start, end = pd.Timestamp(f"{Y}-01-01"), pd.Timestamp(f"{Y+1}-01-01")
        tr = df[df["Date"] < start - pd.Timedelta(days=14)]
        te = df[(df["Date"] >= start) & (df["Date"] < end)].reset_index(drop=True)
        if len(tr) < 20000 or len(te) < 2000 or te["target"].nunique() < 2:
            continue
        sc = StandardScaler().fit(tr[feature_cols].values)
        Xtr, Xte = sc.transform(tr[feature_cols].values), sc.transform(te[feature_cols].values)
        ytr = tr["target"].values
        pos = ytr.mean(); spw = (1 - pos) / pos
        p = np.mean([m.fit(Xtr, ytr).predict_proba(Xte)[:, 1] for m in make_models(spw)], axis=0)
        ens, atr = top30_excess(te, p), top30_excess(te, te["ATR_pct"].values)
        rows.append(dict(year=Y, test_rows=len(te),
                         market_avg_10d=te["fwd_return"].mean(),
                         auc_ensemble=roc_auc_score(te["target"], p),
                         auc_ATR_baseline=roc_auc_score(te["target"], te["ATR_pct"]),
                         ens_top30_excess=ens, ATR_top30_excess=atr, ens_minus_ATR=ens - atr))
        print(f"  finished {Y}", flush=True)
    return pd.DataFrame(rows)

def summarize(res):
    pd.set_option("display.width", 200)
    print("\n" + "=" * 70 + "\nWALK-FORWARD (retrained inside every year)\n" + "=" * 70)
    print(res.round(4).to_string(index=False))
    n = len(res)
    print(f"\nyears tested: {n}")
    print(f"ensemble beats plain-volatility baseline (excess return) in {(res['ens_minus_ATR'] > 0).sum()} of {n} years")
    print(f"average ensemble top-30% excess per 10 days : {res['ens_top30_excess'].mean():.4f}")
    print(f"average plain-volatility top-30% excess      : {res['ATR_top30_excess'].mean():.4f}")
    print(f"average ensemble AUC {res['auc_ensemble'].mean():.3f}  vs  plain-volatility AUC {res['auc_ATR_baseline'].mean():.3f}")
    print(f"years where the ensemble excess was negative: {(res['ens_top30_excess'] < 0).sum()}")
    res.to_csv("walk_forward_results.csv", index=False)
    print("saved walk_forward_results.csv")

if __name__ == "__main__":
    from train import FEATURE_COLS
    df = pickle.load(open("data_cache.pkl", "rb"))
    df["target"] = (df.groupby("Date")["fwd_return"].rank(pct=True) >= 0.70).astype(int)
    last = int(df["Date"].dt.year.max())
    summarize(run(df, FEATURE_COLS, range(2019, last + 1)))
