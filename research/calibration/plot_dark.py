"""Dark-theme copy of the reliability chart for the UI. Reads the SAVED csv/json written by
fit_calibration.py; does not refit anything. Run: python3 research/calibration/plot_dark.py"""
import json, pathlib
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
d = pathlib.Path(__file__).resolve().parent
m = json.loads((d / "calibration_metrics.json").read_text())
cal = pd.read_csv(d / "reliability_calibrated.csv"); raw = pd.read_csv(d / "reliability_raw.csv")
bg, fg = "#0a0a0f", "#d0d0d8"
fig, ax = plt.subplots(figsize=(5.5, 5.5), facecolor=bg)
ax.set_facecolor(bg)
ax.plot([0, 1], [0, 1], "--", color="#888", lw=1, label="perfect calibration")
ax.plot(raw["mean_pred"], raw["observed"], "o-", color="#ff003c", label="raw ensemble score")
ax.plot(cal["mean_pred"], cal["observed"], "s-", color="#00f5ff", label="isotonic calibrated")
ax.axhline(m["base_rate_eval"], color="#ffcc00", lw=0.8, ls=":", label=f"base rate {m['base_rate_eval']:.3f}")
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
ax.set_xlabel("predicted probability (decile mean)", color=fg); ax.set_ylabel("observed top-30% frequency", color=fg)
ax.set_title(f"Reliability, held-out {m['eval_start']} to {m['eval_end']}", color=fg)
ax.tick_params(colors=fg)
for sp in ax.spines.values(): sp.set_color("#444")
leg = ax.legend(fontsize=8, loc="upper left", facecolor=bg, edgecolor="#444")
for t in leg.get_texts(): t.set_color(fg)
fig.tight_layout(); fig.savefig(d / "reliability_dark.png", dpi=130, facecolor=bg)
