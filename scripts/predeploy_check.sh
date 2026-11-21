#!/usr/bin/env bash
# Proves the app runs from COMMITTED files alone.
# Exports the tracked files of a git ref (default HEAD) to a temp dir, builds a fresh venv,
# installs backend/requirements.txt, boots the backend and curls the key endpoints.
# Needs internet (pip + Yahoo data for /predict). Never reads .env or credentials.
# Usage: scripts/predeploy_check.sh [git-ref]      exit 0 = PASS, non-zero = FAIL
set -u
REF="${1:-HEAD}"
PORT="${PORT:-8123}"
ROOT="$(git rev-parse --show-toplevel)"
TMP="$(mktemp -d)"
SERVER_PID=""
cleanup() { [ -n "$SERVER_PID" ] && kill "$SERVER_PID" 2>/dev/null; rm -rf "$TMP"; }
trap cleanup EXIT
fail() { echo "FAIL: $1"; [ -f "$TMP/server.log" ] && { echo "--- last server log lines:"; tail -n 8 "$TMP/server.log" | cut -c1-200; }; exit 1; }

echo "ref: $REF ($(git -C "$ROOT" rev-parse --short "$REF"))"
git -C "$ROOT" archive "$REF" | tar -x -C "$TMP" || fail "git archive"
SECRETS_TRACKED=0
for f in .env backend/google_creds.json; do
  if [ -f "$TMP/$f" ]; then echo "PROBLEM: $f is tracked in $REF (removing it from the temp copy and continuing)"; rm -f "$TMP/$f"; SECRETS_TRACKED=1; fi
done

python3 -m venv "$TMP/venv" || fail "venv"
"$TMP/venv/bin/python" -m pip install -q -r "$TMP/backend/requirements.txt" || fail "pip install requirements.txt"
"$TMP/venv/bin/python" -c "import matplotlib" 2>/dev/null && fail "matplotlib is installed at runtime (should be dev-only)"

cd "$TMP/backend" || fail "cd backend"
env -u GROQ_API_KEY "$TMP/venv/bin/python" -m uvicorn main:app --host 127.0.0.1 --port "$PORT" >"$TMP/server.log" 2>&1 &
SERVER_PID=$!
# first start in a fresh venv is slow (imports compile); allow up to 4 minutes
for i in $(seq 1 240); do curl -s -o /dev/null "http://127.0.0.1:$PORT/health" && break; kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 1; done

code() { curl -s -m 150 -o "$TMP/out.json" -w "%{http_code}" "http://127.0.0.1:$PORT$1"; }
c=$(code /health);               echo "GET /health -> $c"; [ "$c" = 200 ] || fail "/health"
grep -q '"models_ready":true' "$TMP/out.json" || fail "/health says models_ready is not true (committed model files unusable)"
for s in AAPL RELIANCE.NS; do
  c=$(code "/predict?symbol=$s"); echo "GET /predict?symbol=$s -> $c"; [ "$c" = 200 ] || fail "/predict $s"
  grep -q '"calibrated_probability"' "$TMP/out.json" || fail "/predict $s has no calibrated_probability"
done
c=$(code /evidence); echo "GET /evidence -> $c"; [ "$c" = 200 ] || fail "/evidence"
if [ "$SECRETS_TRACKED" = 1 ]; then echo "FAIL: app runs, but a secret file is tracked in $REF (see PROBLEM above). Do not push this history."; exit 2; fi
echo "PASS: app runs from committed files of $REF"
