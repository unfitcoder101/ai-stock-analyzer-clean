"""
Market-data access (yfinance) with small in-process TTL caches.

- fetch_history() raises DataUnavailable instead of returning an empty frame,
  so callers can tell "bad symbol" (404) from "provider failed" (503).
- Price history uses the public Ticker.history(raise_errors=True) API, so provider
  failures arrive as typed exceptions. (yf.download() swallows them, and in yfinance
  1.x it no longer records them in yf.shared._ERRORS, so they used to look like an
  invalid symbol.)
- At most _MAX_CONCURRENT Yahoo requests run at once (scans use thread pools), and
  concurrent requests for the same symbol share one fetch (striped per-symbol locks).
- The cache holds at most _CACHE_MAX entries; expired entries are dropped on read.
- get_stock_data()/get_stock_info() keep their old contract for legacy callers.
"""
import re
import threading
import time
import logging
import warnings
import zlib

import pandas as pd
import yfinance as yf

log = logging.getLogger(__name__)

HISTORY_PERIOD    = "2y"        # >= 252 bars needed for 52-week and MA200 features
HISTORY_TTL       = 15 * 60     # price history
FUNDAMENTALS_TTL  = 24 * 3600   # fundamentals change at most daily
FAILURE_TTL       = 10 * 60     # remember a failed fundamentals fetch briefly (outage back-off)
YF_TIMEOUT        = 15          # seconds per Yahoo request
_MAX_CONCURRENT   = 4

_CACHE_MAX        = 1500        # ~3 entries per symbol for a ~300-symbol scan, plus headroom

_yahoo_slots = threading.BoundedSemaphore(_MAX_CONCURRENT)
_cache = {}                       # key -> (written_at, value); insertion order = write order
_cache_lock = threading.Lock()
# Lock order is always symbol lock -> _yahoo_slots -> _cache_lock. A thread only ever holds
# the lock of one symbol (get_fundamentals -> _get_info re-enters the same one), so no deadlock.
_symbol_locks = [threading.RLock() for _ in range(64)]

# raise_errors is the documented per-call switch in the pinned yfinance (1.7.0); it is
# deprecated in favour of a process-global config flag, which we deliberately avoid.
warnings.filterwarnings("ignore", message="'raise_errors' deprecated", category=DeprecationWarning)


def _symbol_lock(symbol):
    return _symbol_locks[zlib.crc32(str(symbol).upper().encode()) % len(_symbol_locks)]


class DataUnavailable(Exception):
    """kind: invalid_symbol | provider_unavailable | rate_limited | timeout | parse_error | insufficient_history"""
    def __init__(self, status_code, message, kind="provider_unavailable"):
        super().__init__(message)
        self.status_code = status_code
        self.message = message
        self.kind = kind


# Whole-word / exact-phrase patterns only: a bare substring such as "rate" would also
# match words like "accurate" or "separate" and misclassify ordinary errors.
_RATE_RE = re.compile(r"\b(429|too many requests|rate[ _-]?limit(?:ed|ing)?|ratelimit\w*)\b", re.I)
_TIMEOUT_RE = re.compile(r"\b(timed out|time[ _-]?out|timeouterror|readtimeout|connecttimeout)\b", re.I)
_TRANSIENT_RE = re.compile(r"\b(connection (?:error|reset|refused|aborted)|connectionerror|"
                           r"temporarily unavailable|reset by peer|service unavailable|50[234])\b", re.I)


def _classify(text):
    """Map provider error text to a failure kind, or None if it does not look transient."""
    if _RATE_RE.search(text):
        return "rate_limited"
    if _TIMEOUT_RE.search(text):
        return "timeout"
    if _TRANSIENT_RE.search(text):
        return "provider_unavailable"
    return None


_MESSAGES = {
    "rate_limited": "Market data provider is rate-limiting requests; try again in a minute",
    "timeout": "Market data provider timed out; try again shortly",
    "provider_unavailable": "Market data provider unavailable; try again shortly",
}


def _cache_get(key, ttl):
    with _cache_lock:
        hit = _cache.get(key)
        if hit is None:
            return None
        if (time.time() - hit[0]) < ttl:
            return hit[1]
        del _cache[key]                          # expired: free it now
        return None


def _cache_put(key, value):
    with _cache_lock:
        _cache.pop(key, None)                    # re-insert at the newest end
        _cache[key] = (time.time(), value)
        while len(_cache) > _CACHE_MAX:          # evict the oldest writes
            del _cache[next(iter(_cache))]


def clear_cache():
    with _cache_lock:
        _cache.clear()


def _clean_frame(df):
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.loc[:, ~df.columns.duplicated()]
    if "Close" not in df.columns:
        return pd.DataFrame()
    if isinstance(df.index, pd.DatetimeIndex) and df.index.tz is not None:
        df.index = df.index.tz_localize(None)    # same as yf.download(ignore_tz=True) for daily bars
    return df.dropna()


# yfinance exceptions meaning "Yahoo has no data for this symbol/period" (matched by
# class name along the MRO so the check does not depend on yfinance's module layout).
_NO_DATA_ERRORS = {"YFTickerMissingError", "YFPricesMissingError", "YFTzMissingError", "YFInvalidPeriodError"}


def _failure_kind(exc, symbol):
    """Failure kind for an exception from Ticker.history, or None for a genuine no-data result."""
    names = {c.__name__ for c in type(exc).__mro__}
    if "YFRateLimitError" in names:
        return "rate_limited"
    # Remove the symbol so a ticker such as "RATE" or "503.HK" cannot steer the text match.
    text = f"{type(exc).__name__} {exc}".replace(str(symbol), "").replace(str(symbol).upper(), "")
    kind = _classify(text)
    if kind is not None:
        return kind                              # e.g. YFPricesMissingError "(Yahoo status_code = 503)"
    if names & _NO_DATA_ERRORS:
        return None
    return "provider_unavailable"


def _fetch_history_raw(symbol, period, auto_adjust):
    with _yahoo_slots:
        return yf.Ticker(symbol).history(period=period, auto_adjust=auto_adjust, actions=False,
                                         timeout=YF_TIMEOUT, raise_errors=True)


def download(symbol, period, auto_adjust=True):
    """Cached daily OHLCV for one symbol. Raises DataUnavailable(503) on provider errors and
    DataUnavailable(502) on an unreadable response; returns an empty frame when Yahoo reports
    that it has no rows for the symbol."""
    key = ("dl", symbol, period, auto_adjust)
    hit = _cache_get(key, HISTORY_TTL)
    if hit is not None:
        return hit.copy()
    with _symbol_lock(symbol):
        hit = _cache_get(key, HISTORY_TTL)       # another request may have fetched it meanwhile
        if hit is not None:
            return hit.copy()
        for attempt in (1, 2):                   # at most one retry, only for transient errors
            try:
                raw = _fetch_history_raw(symbol, period, auto_adjust)
            except Exception as e:
                kind = _failure_kind(e, symbol)
                if kind is None:
                    return pd.DataFrame()        # Yahoo: no such symbol / no rows (invalid or delisted)
                log.warning("yfinance history failed for %s: %s (%s)", symbol, type(e).__name__, kind)
            else:
                try:
                    df = _clean_frame(raw)
                except Exception as e:
                    log.warning("could not parse Yahoo response for %s: %s", symbol, type(e).__name__)
                    raise DataUnavailable(502, "Market data provider returned an unreadable response", "parse_error")
                if not df.empty:
                    _cache_put(key, df)
                    return df.copy()
                return df                        # no error and no rows: genuinely no data
            if kind == "rate_limited" or attempt == 2:
                raise DataUnavailable(503, _MESSAGES[kind], kind)
            time.sleep(1.5)                      # single backoff; never hammer a rate-limited provider


def fetch_history(symbol, period=HISTORY_PERIOD):
    df = download(symbol, period)
    if df.empty:
        raise DataUnavailable(404, f"No price data found for '{symbol}'. It may be invalid or delisted "
                                   f"(NSE symbols need the .NS suffix, e.g. RELIANCE.NS)", "invalid_symbol")
    return df


def freshness(df, now=None):
    """Age of the newest bar. Daily bars older than ~5 calendar days are labelled stale
    (covers weekends and short exchange holidays)."""
    now = pd.Timestamp.now() if now is None else pd.Timestamp(now)
    last = pd.Timestamp(df.index[-1])
    if now.tzinfo is not None:
        now = now.tz_localize(None)
    if last.tzinfo is not None:
        last = last.tz_localize(None)
    age = (now.normalize() - last.normalize()).days
    return {"last_bar": str(last.date()), "age_days": int(age), "stale": bool(age > 5)}


class FundamentalsSnapshot:
    """The yf.Ticker attributes /predict reads, fetched once and cached for a day.
    Each attribute is None when Yahoo did not provide it."""
    FIELDS = ("info", "quarterly_financials", "earnings_history", "quarterly_balance_sheet", "financials")

    def __init__(self, **kw):
        for f in self.FIELDS:
            setattr(self, f, kw.get(f))

    @property
    def available(self):
        return bool(self.info)


def get_fundamentals(symbol):
    key = ("fund", symbol)
    hit = _cache_get(key, FUNDAMENTALS_TTL)
    if hit is not None:
        return hit
    with _symbol_lock(symbol):
        return _get_fundamentals_locked(symbol, key)


def _get_fundamentals_locked(symbol, key):
    hit = _cache_get(key, FUNDAMENTALS_TTL)      # filled by a concurrent request while we waited
    if hit is not None:
        return hit
    if _cache_get(("fund_failed", symbol), FAILURE_TTL) is not None:
        return FundamentalsSnapshot(info={})     # recent failure: same shape as a fresh failure, no Yahoo calls
    parts = {"info": _get_info(symbol)}
    try:
        t = yf.Ticker(symbol)
        for f in FundamentalsSnapshot.FIELDS[1:]:
            try:
                with _yahoo_slots:
                    parts[f] = getattr(t, f)
            except Exception as e:
                log.info("fundamentals %s.%s unavailable: %s", symbol, f, type(e).__name__)
                parts[f] = None
    except Exception as e:
        log.info("fundamentals for %s unavailable: %s", symbol, type(e).__name__)
    snap = FundamentalsSnapshot(**parts)
    if snap.available:
        _cache_put(key, snap)
    else:
        _cache_put(("fund_failed", symbol), True)   # marker only; never served as data
    return snap


def get_stock_data(symbol):
    """Legacy contract: OHLCV frame, or an empty frame on any failure."""
    try:
        return download(symbol, HISTORY_PERIOD)
    except DataUnavailable:
        return pd.DataFrame()


def _get_info(symbol):
    """Only Ticker.info (one Yahoo call), cached for a day; {} when unavailable."""
    key = ("info", symbol)
    hit = _cache_get(key, FUNDAMENTALS_TTL)
    if hit is not None:
        return hit
    with _symbol_lock(symbol):
        hit = _cache_get(key, FUNDAMENTALS_TTL)
        if hit is not None:
            return hit
        return _fetch_info_locked(symbol, key)


def _fetch_info_locked(symbol, key):
    if _cache_get(("info_failed", symbol), FAILURE_TTL) is not None:
        return {}
    try:
        with _yahoo_slots:
            info = yf.Ticker(symbol).info or {}
    except Exception as e:
        log.info("info for %s unavailable: %s", symbol, type(e).__name__)
        info = {}
    if info:
        _cache_put(key, info)
    else:
        _cache_put(("info_failed", symbol), True)   # marker only; never served as data
    return info


def get_stock_info(symbol):
    info = _get_info(symbol)
    return {
        "name": info.get("longName") or info.get("shortName") or symbol,
        "sector": info.get("sector"),
        "price": info.get("currentPrice"),
    }
