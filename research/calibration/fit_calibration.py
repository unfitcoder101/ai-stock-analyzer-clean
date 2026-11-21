"""Fit + evaluate an isotonic calibrator on walk-forward OUT-OF-SAMPLE ensemble scores.
Score: p_ens__orig_pooled_raw (train.py configuration). Label: target_orig (top 30% of the
universe by 10-day forward return, same definition as train.py).
Fit: folds 2019-2024. Eval: 2025-2026 after a 14-day embargo (labels look 10 bars ahead).
Run: python3 research/calibration/fit_calibration.py
"""
import json, pathlib
import numpy as np, pandas as pd, joblib
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss, log_loss
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC = ROOT / "research/experiments/volatility_adjusted_v1/fold_predictions.pkl"
SCORE, LABEL = "p_ens__orig_pooled_raw", "target_orig"
EMBARGO_DAYS = 14

d = pd.read_pickle(SRC)[["Date", "symbol", "fold", SCORE, LABEL]].dropna()
d["Date"] = pd.to_datetime(d["Date"])
fit = d[d["fold"] <= 2024]
fit_end = fit["Date"].max()
ev = d[(d["fold"] >= 2025) & (d["Date"] > fit_end + pd.Timedelta(days=EMBARGO_DAYS))]
assert fit["Date"].max() < ev["Date"].min()

iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip", increasing=True)
iso.fit(fit[SCORE].values, fit[LABEL].values)

y = ev[LABEL].values
raw = ev[SCORE].values
cal = iso.predict(raw)
base_fit = float(fit[LABEL].mean())
base_ev = float(y.mean())
eps = 1e-6
res = {
    "fit_rows": int(len(fit)), "eval_rows": int(len(ev)),
    "fit_start": str(fit["Date"].min().date()), "fit_end": str(fit_end.date()),
    "eval_start": str(ev["Date"].min().date()), "eval_end": str(ev["Date"].max().date()),
    "embargo_days": EMBARGO_DAYS,
    "base_rate_fit": base_fit, "base_rate_eval": base_ev,
    "brier_raw": float(brier_score_loss(y, raw)),
    "brier_calibrated": float(brier_score_loss(y, cal)),
    "brier_constant_eval_base_rate": float(base_ev * (1 - base_ev)),
    "brier_constant_fit_base_rate": float(brier_score_loss(y, np.full(len(y), base_fit))),
    "logloss_raw": float(log_loss(y, np.clip(raw, eps, 1 - eps))),
    "logloss_calibrated": float(log_loss(y, np.clip(cal, eps, 1 - eps))),
    "logloss_constant_fit_base_rate": float(log_loss(y, np.full(len(y), base_fit))),
    "share_cal_outside_25_35": float(np.mean((cal < 0.25) | (cal > 0.35))),
    "cal_min": float(cal.min()), "cal_max": float(cal.max()),
    "raw_min": float(raw.min()), "raw_max": float(raw.max()),
    "n_distinct_cal_values": int(len(np.unique(cal))),
}
# 10-bin reliability on calibrated outputs (quantile bins) -- held-out
b = pd.qcut(pd.Series(cal).rank(method="first"), 10, labels=False)
rel = pd.DataFrame({"bin": b, "pred": cal, "obs": y}).groupby("bin").agg(
    n=("obs", "size"), mean_pred=("pred", "mean"), observed=("obs", "mean")).reset_index()
rel["bin"] += 1
# same for raw scores
b2 = pd.qcut(pd.Series(raw).rank(method="first"), 10, labels=False)
rel_raw = pd.DataFrame({"bin": b2, "pred": raw, "obs": y}).groupby("bin").agg(
    n=("obs", "size"), mean_pred=("pred", "mean"), observed=("obs", "mean")).reset_index()
rel_raw["bin"] += 1

out = ROOT / "research/calibration"
rel.to_csv(out / "reliability_calibrated.csv", index=False)
rel_raw.to_csv(out / "reliability_raw.csv", index=False)
(out / "calibration_metrics.json").write_text(json.dumps(res, indent=2))
joblib.dump({"model": iso, "score_column": SCORE, "label": LABEL,
             "fit_start": res["fit_start"], "fit_end": res["fit_end"],
             "eval_start": res["eval_start"], "eval_end": res["eval_end"],
             "base_rate_fit": base_fit}, ROOT / "backend/calibration/calibrator.joblib")

fig, ax = plt.subplots(figsize=(5.5, 5.5))
ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
ax.plot(rel_raw["mean_pred"], rel_raw["observed"], "o-", color="#d62728", label="raw ensemble score")
ax.plot(rel["mean_pred"], rel["observed"], "s-", color="#1f77b4", label="isotonic calibrated")
ax.axhline(base_ev, color="gray", lw=0.8, ls=":", label=f"base rate {base_ev:.3f}")
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
ax.set_xlabel("predicted probability (decile mean)"); ax.set_ylabel("observed top-30% frequency")
ax.set_title(f"Reliability, held-out {res['eval_start']} to {res['eval_end']}")
ax.legend(fontsize=8, loc="upper left"); fig.tight_layout()
fig.savefig(out / "reliability.png", dpi=130)
print(json.dumps(res, indent=2)); print(rel.to_string()); print(rel_raw.to_string())
