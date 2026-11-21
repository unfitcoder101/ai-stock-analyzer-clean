"""Repository-level guards: build script, dependency pins, runtime, frontend wiring, secrets."""
import os
import re
import shutil
import subprocess

import joblib
import pytest
from fastapi.testclient import TestClient

from conftest import BACKEND, ARTIFACTS
from model_bundle import load_bundle, ModelBundleError

ROOT = os.path.dirname(BACKEND)
FRONTEND = os.path.join(ROOT, "frontend", "index.html")


def _pins(path):
    out = {}
    for line in open(path):
        line = line.split("#")[0].strip()
        if line:
            m = re.match(r"([A-Za-z0-9_.\-]+)(\[[^\]]*\])?\s*(==\s*(\S+))?", line)
            out[m.group(1).lower()] = m.group(4)
    return out


# ── build.sh ──────────────────────────────────────────────────────────────
def test_build_sh_installs_only_and_fails_fast():
    lines = [l.strip() for l in open(os.path.join(BACKEND, "build.sh")) if l.strip() and not l.lstrip().startswith("#")]
    assert lines == ["set -e", "pip install -r requirements.txt"]


def test_build_sh_propagates_install_failure(tmp_path):
    """Run build.sh with a fake pip that fails: the script must exit non-zero."""
    shutil.copy(os.path.join(BACKEND, "build.sh"), tmp_path / "build.sh")
    (tmp_path / "requirements.txt").write_text("")
    fake_bin = tmp_path / "bin"; fake_bin.mkdir()
    (fake_bin / "pip").write_text("#!/bin/sh\nexit 3\n"); (fake_bin / "pip").chmod(0o755)
    r = subprocess.run(["bash", "build.sh"], cwd=tmp_path, env={"PATH": f"{fake_bin}:/usr/bin:/bin"})
    assert r.returncode != 0


# ── dependency pins / runtime ─────────────────────────────────────────────
def test_requirements_match_lock():
    lock, req = _pins(os.path.join(BACKEND, "requirements.lock.txt")), _pins(os.path.join(BACKEND, "requirements.txt"))
    assert {k: v for k, v in lock.items() if req.get(k) != v} == {}


def test_server_requirements_are_exactly_the_pinned_lock():
    """Render installs requirements.txt: every line must be pinned and in the lock file, and the
    Sheets-only packages must live in requirements-sheets.txt instead."""
    lines = [l.split("#")[0].strip() for l in open(os.path.join(BACKEND, "requirements.txt"))]
    lines = [l for l in lines if l]
    assert all("==" in l for l in lines), [l for l in lines if "==" not in l]
    lock = _pins(os.path.join(BACKEND, "requirements.lock.txt"))
    assert _pins(os.path.join(BACKEND, "requirements.txt")) == lock
    sheets = open(os.path.join(BACKEND, "requirements-sheets.txt")).read()
    assert "gspread" in sheets and "google-auth" in sheets
    assert "-r requirements-sheets" not in open(os.path.join(BACKEND, "build.sh")).read()


def test_installed_core_versions_match_lock():
    import importlib.metadata as md
    lock = _pins(os.path.join(BACKEND, "requirements.lock.txt"))
    for pkg in ("scikit-learn", "xgboost", "shap", "numpy", "pandas", "joblib"):
        assert md.version(pkg) == lock[pkg], pkg


def test_python_version_files_consistent_and_supported():
    versions = {open(os.path.join(ROOT, ".python-version")).read().strip(),
                open(os.path.join(BACKEND, ".python-version")).read().strip(),
                open(os.path.join(BACKEND, "runtime.txt")).read().strip().removeprefix("python-")}
    assert len(versions) == 1
    major, minor, _ = map(int, versions.pop().split("."))
    assert (major, minor) >= (3, 12), "numpy 2.5.3 / xgboost 3.4.1 / shap 0.54.1 require Python >= 3.12"


# ── bundle versioning / metadata ──────────────────────────────────────────
def test_sklearn_version_mismatch_fails_explicitly(tmp_path):
    for f in ARTIFACTS:
        shutil.copy(os.path.join(BACKEND, f), tmp_path / f)
    import sklearn.base
    lr = joblib.load(tmp_path / "lr.pkl")
    real = sklearn.base.__version__
    sklearn.base.__version__ = "0.0.1"          # __getstate__ stamps this into the pickle
    try:
        joblib.dump(lr, tmp_path / "lr.pkl")
    finally:
        sklearn.base.__version__ = real
    with pytest.raises(ModelBundleError, match="pickled with scikit-learn 0.0.1"):
        load_bundle(str(tmp_path))


def test_health_exposes_bundle_metadata_without_paths(offline, loaded_models):
    h = TestClient(loaded_models.app).get("/health").json()
    meta = h["bundle"]
    assert set(meta["files_sha256_12"]) == set(ARTIFACTS)
    assert meta["sklearn_version"] and meta["xgboost_version"]
    assert BACKEND not in str(h)          # no filesystem paths leaked


# ── frontend wiring ───────────────────────────────────────────────────────
def _frontend_calls():
    html = open(FRONTEND).read()
    calls = set()
    for m in re.finditer(r"api\(`(/[a-z\-/]+)[^`]*`(?:\s*,\s*\{[^}]*method:\s*'(\w+)')?", html):
        calls.add((m.group(1), (m.group(2) or "GET").upper()))
    return html, calls


def test_every_frontend_call_has_a_backend_route(loaded_models):
    _, calls = _frontend_calls()
    routes = {(r.path, m) for r in loaded_models.app.routes for m in getattr(r, "methods", ())}
    assert calls, "no API calls found in frontend"
    missing = {c for c in calls if c not in routes}
    assert not missing, missing
    retired = {"/simulate-profit", "/portfolio-backtest"}
    assert not {p for p, _ in calls} & retired


def test_frontend_reads_predictions_read_only_and_has_disclaimer():
    html, calls = _frontend_calls()
    assert ("/paper-trades/track", "POST") in calls
    assert "track=false" in html and "track=true" not in html
    assert "Educational use only. Not investment advice." in html
    assert "127.0.0.1:8000" in html          # local dev uses the local backend


def test_no_secrets_in_frontend_or_tracked_sources():
    pats = [r"BEGIN PRIVATE KEY", r"gsk_[A-Za-z0-9]{20,}", r"AIza[0-9A-Za-z_\-]{30,}", r"\"private_key\"\s*:"]
    files = [FRONTEND, os.path.join(ROOT, "frontend", "config.js")] + \
            [os.path.join(BACKEND, f) for f in os.listdir(BACKEND) if f.endswith(".py")]
    hits = [(f, p) for f in files for p in pats if re.search(p, open(f, errors="ignore").read())]
    assert hits == []


def test_credentials_are_gitignored_and_untracked():
    r = subprocess.run(["git", "check-ignore", "-q", "backend/google_creds.json"], cwd=ROOT)
    assert r.returncode == 0
    tracked = subprocess.run(["git", "ls-files", "--cached"], cwd=ROOT, capture_output=True, text=True).stdout.split()
    assert "backend/google_creds.json" not in tracked and ".env" not in tracked


def _csp():
    toml = open(os.path.join(ROOT, "frontend", "netlify.toml")).read()
    policy = re.search(r'Content-Security-Policy\s*=\s*"([^"]+)"', toml).group(1)
    return {d.split()[0]: d.split()[1:] for d in (x.strip() for x in policy.split(";")) if d}


def test_csp_allows_exactly_what_the_page_loads_and_stays_strict():
    """Static check only: a real browser is needed to prove the CSP is enforced as intended."""
    html = open(FRONTEND).read()
    csp = _csp()
    cfg = open(os.path.join(ROOT, "frontend", "config.js")).read()     # the production API URL now lives only here
    prod_api = re.search(r'ORACLE_API_PRODUCTION\s*=\s*"(https://[a-z0-9.\-]+\.onrender\.com)"', cfg).group(1)
    assert prod_api in csp["connect-src"]
    for src in re.findall(r'<script[^>]+src="(https://[^/"]+)', html):
        assert src in csp["script-src"], src
    for frame in re.findall(r'src="(https://[^/"]+)/widgetembed', html):
        assert frame in csp["frame-src"], frame
    for d, values in csp.items():
        assert "*" not in values and "'unsafe-eval'" not in values, d
    assert csp["default-src"] == ["'self'"] and csp["form-action"] == ["'none'"]


@pytest.fixture
def sheets_sync(monkeypatch):
    """Import sheets_sync without gspread/google-auth installed and without any network."""
    import importlib, sys, types
    calls = []
    google = types.ModuleType("google"); oauth2 = types.ModuleType("google.oauth2")
    sa = types.ModuleType("google.oauth2.service_account")
    sa.Credentials = type("C", (), {"from_service_account_file": staticmethod(lambda p, scopes: calls.append(p) or "creds")})
    gs = types.ModuleType("gspread")
    gs.authorize = lambda c: type("G", (), {"open": staticmethod(lambda name: "sheet")})()
    for name, mod in {"google": google, "google.oauth2": oauth2, "google.oauth2.service_account": sa, "gspread": gs}.items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.delitem(sys.modules, "sheets_sync", raising=False)
    mod = importlib.import_module("sheets_sync")
    return mod, calls


def test_sheets_sync_has_no_in_repo_credential_default(sheets_sync, monkeypatch):
    mod, calls = sheets_sync
    monkeypatch.setattr(mod, "CREDS_FILE", "")
    with pytest.raises(SystemExit) as e:
        mod.get_sheet()
    assert "GOOGLE_APPLICATION_CREDENTIALS is not set" in str(e.value) and calls == []


def test_sheets_sync_missing_file_is_a_clean_error(sheets_sync, monkeypatch, tmp_path):
    mod, calls = sheets_sync
    monkeypatch.setattr(mod, "CREDS_FILE", str(tmp_path / "nope.json"))
    with pytest.raises(SystemExit) as e:
        mod.get_sheet()
    assert "does not point to an existing file" in str(e.value) and calls == []
    assert str(tmp_path) not in str(e.value)


def test_sheets_sync_refuses_credentials_inside_repo(sheets_sync, monkeypatch, tmp_path):
    mod, calls = sheets_sync
    inside = os.path.join(BACKEND, "tests", "__fake_creds_for_test.json")   # never created with real data
    open(inside, "w").close()
    try:
        monkeypatch.setattr(mod, "CREDS_FILE", inside)
        with pytest.raises(SystemExit) as e:
            mod.get_sheet()
        assert "inside the repository" in str(e.value) and calls == []
    finally:
        os.remove(inside)
    outside = tmp_path / "sa.json"; outside.write_text("{}")
    monkeypatch.setattr(mod, "CREDS_FILE", str(outside))
    assert mod.get_sheet() == "sheet" and calls == [os.path.realpath(outside)]


def test_api_server_never_reads_google_credentials():
    for f in ("main.py", "data.py", "ai.py", "model_bundle.py", "features.py", "ratelimit.py"):
        src = open(os.path.join(BACKEND, f)).read()
        assert "google_creds" not in src and "GOOGLE_APPLICATION_CREDENTIALS" not in src and "gspread" not in src, f


def test_no_secret_patterns_in_any_committable_file():
    """Scans every file git would commit (tracked + untracked-not-ignored). Reports file names only."""
    pats = [r"-----BEGIN [A-Z ]*PRIVATE KEY-----", r"\bgsk_[A-Za-z0-9]{20,}", r"\bAIza[0-9A-Za-z_\-]{30,}",
            r"\"private_key\"\s*:\s*\"-----", r"\bsk-[A-Za-z0-9]{32,}", r"\bghp_[A-Za-z0-9]{30,}", r"\bAKIA[0-9A-Z]{16}\b"]
    files = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"], cwd=ROOT,
                           capture_output=True, text=True).stdout.split("\n")
    staged_deleted = set(subprocess.run(["git", "diff", "--cached", "--name-only", "--diff-filter=D"], cwd=ROOT,
                                        capture_output=True, text=True).stdout.split())
    hits = []
    for f in files:
        p = os.path.join(ROOT, f)
        if not f or f in staged_deleted or not os.path.isfile(p) or os.path.getsize(p) > 2_000_000 or f.endswith((".pkl", ".png")):
            continue
        if f == "backend/tests/test_repo_safety.py":           # this file contains the patterns themselves
            continue
        text = open(p, errors="ignore").read()
        hits += [f for pat in pats if re.search(pat, text)]
    assert hits == [], sorted(set(hits))
