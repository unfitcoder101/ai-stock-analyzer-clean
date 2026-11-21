// Deployment configuration for the static frontend. This is the ONLY place API URLs live.
//
// ORACLE_API_BASE        explicit override for any host (leave "" to auto-select, see below)
// ORACLE_API_LOCAL       used when the page is opened from localhost / 127.0.0.1 (default below)
// ORACLE_API_PRODUCTION  used on every other host, e.g. Netlify. Set it to YOUR Render URL
//                        and add the same URL to connect-src in netlify.toml. The backend env var
//                        ALLOWED_ORIGINS must contain the Netlify site URL. See docs/DEPLOY.md.
// Local default (used on localhost / 127.0.0.1): http://127.0.0.1:8000, set in ORACLE_API_LOCAL below.
// Query-string override for quick tests: ?api=http://127.0.0.1:8000
window.ORACLE_API_LOCAL = "http://127.0.0.1:8000";
window.ORACLE_API_PRODUCTION = "https://ai-stock-analyzer-clean.onrender.com";
// Automatic choice: opened on localhost or 127.0.0.1 -> local backend; any other host -> the Render backend.
window.ORACLE_API_BASE = (["localhost", "127.0.0.1"].indexOf(window.location.hostname) !== -1)
  ? window.ORACLE_API_LOCAL : window.ORACLE_API_PRODUCTION;
