"""
Load and validate the serving model bundle.

The bundle is only accepted if every artifact loads and agrees with
features.MODEL_FEATURES (names, order, count). Nothing here ever trains or
writes files: an invalid bundle leaves the API in an explicit "unavailable"
state instead of silently serving a different model.
"""
import hashlib
import os
import warnings

import joblib
import numpy as np
import sklearn
import xgboost

from features import MODEL_FEATURES, check_feature_list, FeatureMismatchError

REQUIRED_FILES = {
    "dt": "dt.pkl", "rf": "rf.pkl", "lr": "lr.pkl", "xgb": "xgb.pkl", "gb": "gb.pkl",
    "scaler": "scaler.pkl", "explainer": "explainer.pkl", "feature_cols": "feature_cols.pkl",
}
MODEL_KEYS = ("dt", "rf", "lr", "xgb", "gb")


class ModelBundleError(RuntimeError):
    pass


def load_bundle(base_dir):
    """Return a dict of validated artifacts or raise ModelBundleError (never retrains)."""
    try:
        return _load_and_validate(base_dir)
    except ModelBundleError:
        raise
    except Exception as e:
        # any unexpected artifact shape (wrong object type, non-list feature file, ...) is still an invalid bundle
        raise ModelBundleError(f"model bundle validation failed: {type(e).__name__}") from None


def _load_and_validate(base_dir):
    missing = [f for f in REQUIRED_FILES.values() if not os.path.isfile(os.path.join(base_dir, f))]
    if missing:
        raise ModelBundleError(f"missing model files: {missing}")

    bundle = {}
    for key, fname in REQUIRED_FILES.items():
        # scikit-learn emits InconsistentVersionWarning while unpickling an estimator saved by
        # another version; record warnings here even though main.py ignores warnings globally.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                bundle[key] = joblib.load(os.path.join(base_dir, fname))
            except Exception as e:
                raise ModelBundleError(f"could not load {fname}: {type(e).__name__}") from None
        for w in caught:
            if type(w.message).__name__ == "InconsistentVersionWarning":
                saved = getattr(w.message, "original_sklearn_version", "?")
                raise ModelBundleError(f"{fname} was pickled with scikit-learn {saved}, installed is {sklearn.__version__}")

    try:
        check_feature_list(bundle["feature_cols"])
    except FeatureMismatchError as e:
        raise ModelBundleError(str(e)) from None
    n = len(MODEL_FEATURES)

    scaler = bundle["scaler"]
    if getattr(scaler, "n_features_in_", None) != n:
        raise ModelBundleError(f"scaler expects {getattr(scaler, 'n_features_in_', '?')} features, serving uses {n}")

    probe = scaler.transform(np.zeros((1, n)))
    for key in MODEL_KEYS:
        m = bundle[key]
        if getattr(m, "n_features_in_", None) != n:
            raise ModelBundleError(f"{key} model expects {getattr(m, 'n_features_in_', '?')} features, serving uses {n}")
        if list(getattr(m, "classes_", [])) != [0, 1]:
            raise ModelBundleError(f"{key} model is not a binary 0/1 classifier")
        try:
            p = m.predict_proba(probe)
        except Exception as e:
            raise ModelBundleError(f"{key} model failed a test prediction: {type(e).__name__}") from None
        if p.shape != (1, 2) or not np.isfinite(p).all():
            raise ModelBundleError(f"{key} model returned an invalid probability array")

    try:
        sv = np.asarray(bundle["explainer"].shap_values(probe))
    except Exception as e:
        raise ModelBundleError(f"SHAP explainer failed a test explanation: {type(e).__name__}") from None
    if sv.shape[-1] != n:
        raise ModelBundleError(f"SHAP explainer returned {sv.shape[-1]} values, expected {n}")

    bundle["feature_cols"] = list(bundle["feature_cols"])
    bundle["metadata"] = {
        "sklearn_version": sklearn.__version__,
        "xgboost_version": xgboost.__version__,
        "files_sha256_12": {f: hashlib.sha256(open(os.path.join(base_dir, f), "rb").read()).hexdigest()[:12]
                            for f in REQUIRED_FILES.values()},
    }
    return bundle
