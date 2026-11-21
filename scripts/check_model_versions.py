"""Report the library versions the model files need and compare with backend/requirements.txt pins.
Run: python3 scripts/check_model_versions.py   (reads the pickles, which are this repo's own artifacts)"""
import json, pathlib, re, importlib.metadata as md
root = pathlib.Path(__file__).resolve().parents[1]
pins = dict(re.findall(r"^([A-Za-z0-9_\-]+)(?:\[.*\])?==([\w.]+)", (root / "backend/requirements.txt").read_text(), re.M))
cfg = json.loads((root / "research/experiments/volatility_adjusted_v1/experiment_config.json").read_text())
print("training run versions (experiment_config.json):", {k: cfg[k] for k in ("python", "sklearn", "xgboost", "pandas", "numpy")})
bad = 0
for name, trained in (("scikit-learn", cfg["sklearn"]), ("xgboost", cfg["xgboost"]), ("pandas", cfg["pandas"]), ("numpy", cfg["numpy"])):
    pin = pins.get(name)
    ok = pin == trained
    bad += not ok
    print(f"{name:13} trained={trained} requirements.txt={pin} installed={md.version(name)} {'OK' if ok else 'MISMATCH'}")
print("joblib       ", "requirements.txt=" + str(pins.get("joblib")), "installed=" + md.version("joblib"))
import joblib, warnings
warnings.simplefilter("error")      # an sklearn/xgboost version warning on load becomes an error
for f in ["dt", "rf", "lr", "xgb", "gb", "scaler", "explainer", "feature_cols"]:
    try:
        joblib.load(root / "backend" / f"{f}.pkl"); print(f"{f}.pkl loads cleanly with the installed versions")
    except Exception as e:
        bad += 1; print(f"{f}.pkl PROBLEM: {type(e).__name__}")
raise SystemExit(1 if bad else 0)
