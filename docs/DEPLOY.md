# Deploy steps (manual; nothing here has been deployed)

Framing: rigorous methodology, not new science. No trading edge is claimed.

## 0. Before you push
0. `.env` and `backend/google_creds.json` are no longer tracked on this branch (they stay on your disk, git-ignored), but **they are still in older commits**. Before pushing anywhere shared: rotate every key that was in them (the Groq key in particular), then remove them from history (for example `git filter-repo --invert-paths --path .env --path backend/google_creds.json`) or push to a fresh repository. `.env.example` lists the variable names to set.
1. Decide on the 8 model files (see `docs/RELEASE_DECISIONS.md`). The committed `.pkl` files use older feature names than the code; the app only works from committed files after the new ones are committed.
2. `scripts/predeploy_check.sh` must print `PASS` (it builds a clean copy of committed files, installs requirements in a fresh venv and curls /health, /predict AAPL, /predict RELIANCE.NS, /evidence).

## 1. Push
`git push -u origin release-candidate` (or merge into main first, your choice).

## 2. Backend on Render
1. Render dashboard -> New -> Blueprint (reads `render.yaml`) or New -> Web Service from this repo.
2. If creating manually: runtime Python, build `pip install -r backend/requirements.txt`, start `cd backend && uvicorn main:app --host 0.0.0.0 --port $PORT`, health check path `/health`, environment variable `PYTHON_VERSION=3.14.7`.
3. Environment variables (set values in the dashboard, never in files):
   - `GROQ_API_KEY` (optional; without it the explainer shows the template)
   - `ALLOWED_ORIGINS` = your Netlify URL, e.g. `https://your-site.netlify.app` (comma list for more)
   - `TRUSTED_CLIENT_IP_HEADER` leave unset (see RELEASE_DECISIONS.md)
4. Deploy. Free hosting sleeps when idle: the first request can take about a minute.
5. Test (replace the URL):
   - `curl https://YOUR-BACKEND.onrender.com/health`
   - `curl "https://YOUR-BACKEND.onrender.com/predict?symbol=AAPL"`
   - `curl "https://YOUR-BACKEND.onrender.com/predict?symbol=RELIANCE.NS"`
   - `curl https://YOUR-BACKEND.onrender.com/evidence`

## 3. Frontend on Netlify
1. New site from Git, repo root. `netlify.toml` sets publish = `frontend`, no build command.
2. Edit `frontend/config.js`: set `window.ORACLE_API_PRODUCTION` to your Render URL.
3. Edit the `connect-src` list in `netlify.toml` (and `frontend/netlify.toml`) so it contains the same Render URL; otherwise the browser blocks the API calls.
4. Commit, push, let Netlify redeploy.
5. Put the final Netlify URL into `ALLOWED_ORIGINS` on Render and redeploy the backend.

## 4. Check the live site
Open the Netlify URL, wait up to a minute for the backend to wake, search AAPL and RELIANCE.NS. Confirm: calibrated chance, "not financial advice" label, explanation badge, and Model Evaluation tab showing the evidence card and chart.

## Rollback
Render: service -> Deploys -> pick the previous deploy -> Rollback. Netlify: Deploys -> pick the previous deploy -> Publish deploy. Git: `git revert` the bad commit on the branch and push.
