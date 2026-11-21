# Release decisions (branch `release-candidate`, nothing pushed or deployed)

## 1. Model files: DECIDED yes, committed on release-candidate (6627f6b)
Status below is from before the commit. Findings (sizes in bytes, committed `HEAD` vs working tree):

| file | HEAD | working tree |
|---|---|---|
| dt.pkl | 10,201 | 11,001 |
| rf.pkl | 4,418,697 | 7,784,057 |
| lr.pkl | 1,039 | 1,039 |
| xgb.pkl | 986,658 | 1,209,678 |
| gb.pkl | 498,952 | 502,120 |
| scaler.pkl | 1,111 | 1,111 |
| explainer.pkl | 3,548,558 | 4,087,454 |
| feature_cols.pkl | 265 | 289 |

- All 8 are tracked, not ignored, and show ` M` (modified) in `git status`. Working-tree total about 13.6 MB; none near GitHub's 100 MB limit. No blob over 20 MB exists in history.
- The committed `feature_cols.pkl` lists the OLD feature names (`ATR`, `MA20`, `MA50`, `MA150`, `MA200`: raw price levels). The working-tree one lists the ratio features (`ATR_pct`, `dist_MA20`, `dist_MA50`, `dist_MA150`, `dist_MA200`) that the committed `main.py` / `features.py` expect. Both have 22 features.
- Library versions: the training run recorded in `research/experiments/volatility_adjusted_v1/experiment_config.json` (Python 3.14.7, scikit-learn 1.9.1, xgboost 3.4.1, pandas 3.0.6, numpy 2.5.3) equals the pins in `backend/requirements.txt` and the installed versions. All 8 files load without warnings (`python3 scripts/check_model_versions.py`). Pickles do not store versions, so the match is to the training run, not read from the files.
- **Recommendation: yes, commit them.** The committed set is the old model; the app and its calibrator/explainer were built and tested against the working-tree set. Deploying from the committed set cannot match the code. Retraining is not needed and was not done. (`scripts/predeploy_check.sh` shows the committed-only result; see section 6.)

## 2. Files the backend needs at runtime
| item | tracked | size | ignored |
|---|---|---|---|
| 8 model `.pkl` files | yes (modified, see above) | about 13.6 MB | no |
| `backend/calibration/calibrator.joblib` | yes | 1,921 B | no |
| `docs/evidence.json` | yes | 5,759 B | no |
| `backend/walk_forward_results.csv` | yes | 1,188 B | no |
| `backend/model_bundle.py`, `features.py`, `ratelimit.py` | **were untracked; committed on this branch** | small | no |
| `backend/data.py`, `ai.py`, `requirements.txt`, `runtime.txt`, `build.sh`, `.python-version` | were modified in the working tree; committed on this branch | small | no |
| `backend/data_cache.pkl` | no | 129,140,443 B | yes (`.gitignore`), not needed at runtime (training/diagnostic scripts only). It must stay ignored: it is over GitHub's 100 MB limit |

Without the three untracked modules the app does not start (`ModuleNotFoundError: model_bundle`): `main.py` imports them.
`backend/tests/` and many helper files (`patch*.py`, `*_log*.txt`, `safe_output.py`) are still untracked; they are not needed to run the app.

## 3. BLOCKER: secrets are in git history
`.env` and `backend/google_creds.json` are tracked in `HEAD` and in history (`git log -- .env` shows commits). Their deletion is staged in the index but not committed, and deleting a file does not remove it from history. I did not open either file. The Google service-account key is already revoked per your note. I cannot tell what `.env` contains; treat any key in it as exposed. Before any push to a public or shared remote: rotate those keys, and either scrub history (for example `git filter-repo --invert-paths --path .env --path backend/google_creds.json`) or push to a fresh repository. `scripts/predeploy_check.sh` exits non-zero while these are tracked.

## 4. Client IP / rate limiting (`CF-Connecting-IP`)
- Code: `ratelimit.client_identity` and `TRUSTED_CLIENT_IP_HEADER` in `main.py`. Default is empty: **no forwarded header is trusted**, the TCP peer address is used. `X-Forwarded-For` is never used.
- If `TRUSTED_CLIENT_IP_HEADER=CF-Connecting-IP` is set, the header value (one valid IP, at most 64 chars) becomes the rate-limit identity.
- Risk of setting it: if the app is reachable without Cloudflare overwriting the header, any caller can forge it and bypass or dodge rate limits. Whether Render's front end overwrites it is **unverified** (see SECURITY.md section 4a).
- Risk of leaving it unset: behind a proxy the peer address is the proxy, so users may share one rate-limit bucket (safe against spoofing, but one heavy user can throttle everyone).
- This already behaves like the requested `TRUST_CF_IP` flag (opt-in, off by default), so no code was changed. `render.yaml` lists the variable name only; leave it unset until the black-box test in SECURITY.md passes.

## 5. Other settings
- CORS: `ALLOWED_ORIGINS` (comma list) already read from the environment; the built-in default holds local origins plus the old Netlify site. Set it to your Netlify URL.
- Frontend API URLs: only in `frontend/config.js`. `netlify.toml` `connect-src` also lists the backend URL and must be updated to match.
- Render: `render.yaml` is prepared but unverified on Render itself. It does not set `rootDir`, so `docs/evidence.json` stays reachable.
- `matplotlib` is only in `requirements-dev.txt`; `scripts/predeploy_check.sh` fails if it is installed at runtime.

## 6. Predeploy proof (`scripts/predeploy_check.sh`, committed files only, fresh venv)
Run on `release-candidate` with the 8 model files NOT committed: **FAIL, as expected.** `requirements.txt` installs cleanly, the server starts, but `GET /health` returns 503: "Model bundle invalid: feature list mismatch ... missing dist_MA20, dist_MA50, dist_MA150, dist_MA200, ATR_pct". That is the old committed `feature_cols.pkl`. The script also reports the tracked `.env` / `google_creds.json` and exits non-zero while they are tracked.
An earlier run on the branch before the runtime modules were committed failed at import (`No module named 'model_bundle'`); that is fixed.
Re-run after your decisions: `scripts/predeploy_check.sh` (needs internet). It should pass only once the model files are committed and the secret files are no longer tracked.

## 7. Latest predeploy result
`scripts/predeploy_check.sh` on HEAD after the model files and the secret untracking were committed: **PASS** (/health 200, /predict AAPL 200, /predict RELIANCE.NS 200, /evidence 200, from a clean export in a fresh venv).
