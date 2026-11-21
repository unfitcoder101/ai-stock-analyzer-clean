"""Apply the saved isotonic calibrator to an ensemble score.

Input is the raw ensemble score in 0..1 (mean predict_proba). Output is the calibrated chance
of finishing in the top 30% of the universe over 10 trading days. It is NOT a profit forecast.
If the calibrator file is missing or broken, calibrate() returns None; it never returns the raw
score in place of a probability.
"""
import logging
import pathlib

log = logging.getLogger(__name__)

CALIBRATOR_PATH = pathlib.Path(__file__).with_name("calibrator.joblib")
NOTE_OK = ("Calibrated chance of finishing in the top 30% of the universe over 10 trading days "
           "(random = 30%). Fitted on walk-forward out-of-sample scores; approximate. Not a profit forecast.")
NOTE_MISSING = "Calibrator unavailable; no probability shown."

_cache = {"path": None, "bundle": None}


def _load(path=None):
    path = pathlib.Path(path) if path else CALIBRATOR_PATH
    if _cache["path"] == path and _cache["bundle"] is not None:
        return _cache["bundle"]
    try:
        import joblib
        bundle = joblib.load(path)
        _ = bundle["model"]
    except Exception as e:  # missing file, bad pickle, missing sklearn
        log.warning("calibrator not loaded: %s", type(e).__name__)
        return None
    _cache["path"], _cache["bundle"] = path, bundle
    return bundle


def calibrate(score, path=None):
    """score in 0..1 -> calibrated probability in 0..1, or None if unavailable."""
    try:
        s = float(score)
    except (TypeError, ValueError):
        return None
    if s != s:  # NaN
        return None
    bundle = _load(path)
    if bundle is None:
        return None
    s = min(max(s, 0.0), 1.0)
    p = float(bundle["model"].predict([s])[0])
    return min(max(p, 0.0), 1.0)


def calibration_fields(score, path=None):
    p = calibrate(score, path)
    if p is None:
        return {"calibrated_probability": None, "calibration_note": NOTE_MISSING}
    return {"calibrated_probability": round(p, 4), "calibration_note": NOTE_OK}
