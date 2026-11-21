import json
import pathlib

import joblib
import numpy as np
import pytest

from calibration import apply as cal

ROOT = pathlib.Path(__file__).resolve().parents[2]


def test_monotonic_and_bounds():
    xs = np.linspace(-0.2, 1.2, 300)
    ys = [cal.calibrate(x) for x in xs]
    assert all(y is not None and 0.0 <= y <= 1.0 for y in ys)
    assert all(b >= a - 1e-12 for a, b in zip(ys, ys[1:]))


def test_bad_input_returns_none():
    assert cal.calibrate(None) is None
    assert cal.calibrate(float("nan")) is None
    assert cal.calibrate("abc") is None


def test_missing_file_returns_none_not_raw(tmp_path):
    missing = tmp_path / "nope.joblib"
    assert cal.calibrate(0.62, path=missing) is None
    f = cal.calibration_fields(0.62, path=missing)
    assert f["calibrated_probability"] is None
    assert "unavailable" in f["calibration_note"].lower()


def test_fields_present_when_file_ok():
    f = cal.calibration_fields(0.5)
    assert 0.0 <= f["calibrated_probability"] <= 1.0
    assert "not a profit forecast" in f["calibration_note"].lower()


def test_leakage_fit_dates_precede_eval_dates():
    b = joblib.load(cal.CALIBRATOR_PATH)
    assert b["fit_end"] < b["eval_start"]
    m = json.loads((ROOT / "research/calibration/calibration_metrics.json").read_text())
    assert m["fit_end"] < m["eval_start"]
    assert (b["fit_end"], b["eval_start"]) == (m["fit_end"], m["eval_start"])
