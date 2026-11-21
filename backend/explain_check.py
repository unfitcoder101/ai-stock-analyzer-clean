"""Grounded explainer: the LLM only sees a `facts` dict, and its text is shown only if every
number in it can be matched to a value in `facts` and no advice phrase appears.

This checks NUMBERS and PHRASES. It does not check meaning: a text can use correct numbers in
a misleading sentence. Spelled-out numbers ("thirty percent") are only caught when followed by
"percent"/"per cent". Signed values must be quoted with their sign.
"""
import logging
import os
import re

log = logging.getLogger(__name__)

HORIZON_DAYS = 10
RANDOM_BASELINE_PCT = 30.0  # a random stock lands in the top 30% with probability 30%

# Single place for advice / certainty language. Regexes, matched case-insensitively.
BANNED_PHRASES = [
    r"you should (?:buy|sell|invest|hold)",
    r"\bguarantee[ds]?\b",
    r"\bwill (?:rise|go up|increase|surge|rally|soar|climb|gain)\b",
    r"\bsure\b",
    r"\brisk[- ]free\b",
    r"\b(?:can(?:'|’)?t|cannot|can not) lose\b",
    r"\bno risk\b",
    r"\bdefinitely\b",
    r"\b(?:buy|sell) (?:now|immediately)\b",
    r"\bmust (?:buy|sell)\b",
]

# Tolerance: a text number n written with d decimals matches fact v if |n - v| <= 0.5 * 10**-d,
# i.e. n is v rounded to the precision shown in the text. Keys ending in _pct also match v/100.
_NUM = re.compile(r"(?<![\w.])([-\u2010\u2011\u2012\u2013\u2212]?)(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(\s*%)?")
_ISO_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_IDENT = re.compile(r"\b[A-Za-z_]+[A-Za-z_]*\d+[A-Za-z_\d]*\b")  # MA200, dist_MA20, RSI14
_WORDNUM = re.compile(
    r"\b(zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty|thirty|"
    r"forty|fifty|sixty|seventy|eighty|ninety|hundred)(?:[- ](?:one|two|three|four|five|six|seven|"
    r"eight|nine))?\s+(?:percent|per cent)\b", re.I)


def _flatten_numbers(facts):
    """(name, value) for every numeric fact; bools excluded; recurses into dicts/lists."""
    out = []

    def walk(prefix, v):
        if isinstance(v, bool) or v is None:
            return
        if isinstance(v, (int, float)):
            out.append((prefix, float(v)))
        elif isinstance(v, dict):
            for k, x in v.items():
                walk(f"{prefix}.{k}" if prefix else str(k), x)
        elif isinstance(v, (list, tuple)):
            for i, x in enumerate(v):
                walk(f"{prefix}[{i}]", x)

    walk("", facts)
    return out


def _allowed_values(facts):
    vals = []
    for name, v in _flatten_numbers(facts):
        vals.append(v)
        if name.endswith("_pct") or "_pct." in name:
            vals.append(v / 100.0)
    return vals


def _strip_known_strings(text, facts):
    """Remove ISO dates, identifiers like MA200, and the symbol so their digits are not 'numbers'."""
    t = _ISO_DATE.sub(" ", text)
    sym = str((facts or {}).get("symbol") or "")
    if sym:
        t = re.sub(re.escape(sym), " ", t, flags=re.I)
    return _IDENT.sub(" ", t)


def extract_numbers(text, facts=None):
    """Return list of (raw_string, value, decimals)."""
    t = _strip_known_strings(text or "", facts)
    found = []
    for m in _NUM.finditer(t):
        sign, whole, frac, pct = m.groups()
        # a minus glued to a digit that follows a digit/letter/closing bracket is a range or hyphen
        start = m.start(1)
        if sign and start > 0 and (t[start - 1].isalnum() or t[start - 1] in ")]"):
            sign = ""
        decimals = len(frac) - 1 if frac else 0
        val = float(whole.replace(",", "") + (frac or ""))
        if sign:
            val = -val
        found.append((m.group(0).strip(), val, decimals))
    return found


def _matches(val, decimals, allowed):
    tol = 0.5 * 10 ** (-decimals) + 1e-9
    return any(abs(val - a) <= tol for a in allowed)


def verify_explanation(text, facts):
    """-> {ok, unverified_numbers, banned_phrases}"""
    allowed = _allowed_values(facts)
    unverified = [raw for raw, val, d in extract_numbers(text, facts) if not _matches(val, d, allowed)]
    unverified += [f"{m.group(0)} (spelled-out)" for m in _WORDNUM.finditer(text or "")]
    banned = []
    for pat in BANNED_PHRASES:
        m = re.search(pat, text or "", re.I)
        if m:
            banned.append(m.group(0))
    return {"ok": not unverified and not banned, "unverified_numbers": unverified, "banned_phrases": banned}


# ---------------------------------------------------------------- facts + template

def build_facts(symbol, date, ml_score, calibrated_probability, verdict, shap, top_k=3):
    """facts dict, the ONLY data the LLM sees. ml_score is 0-100. calibrated_probability is 0-1 or None.
    shap is {feature: value} (log-odds); the top_k by absolute value are kept."""
    drivers = []
    for name, v in list((shap or {}).items())[:top_k]:
        drivers.append({"feature": str(name), "shap_log_odds": round(float(v), 3)})
    return {
        "symbol": str(symbol),
        "date": str(date),
        "horizon_days": HORIZON_DAYS,
        "verdict": str(verdict),
        "ml_score": round(float(ml_score), 1),
        "score_scale_max": 100,
        "calibrated_probability_pct": None if calibrated_probability is None else round(float(calibrated_probability) * 100, 1),
        "random_baseline_pct": RANDOM_BASELINE_PCT,
        "top_drivers": drivers,
    }


def template_explanation(facts):
    p = facts.get("calibrated_probability_pct")
    parts = [f"{facts['symbol']} on {facts['date']}: the rule engine verdict is {facts['verdict']} (a paper-trade rule, not advice)."]
    parts.append(f"The raw ensemble score is {facts['ml_score']} out of 100; it is a ranking score, not a probability.")
    if p is None:
        parts.append("No calibrated probability is available.")
    else:
        parts.append(f"The calibrated chance of finishing in the top {int(RANDOM_BASELINE_PCT)}% of the universe over "
                     f"{facts['horizon_days']} trading days is {p}%, compared with {int(RANDOM_BASELINE_PCT)}% for a random stock.")
    drv = facts.get("top_drivers") or []
    if drv:
        bits = []
        for d in drv:
            sign = "raises" if d["shap_log_odds"] >= 0 else "lowers"
            bits.append(f"{d['feature']} ({d['shap_log_odds']}, {sign} the score)")
        parts.append("Largest model drivers (SHAP, log-odds): " + ", ".join(bits) + ".")
    parts.append("This is not a profit forecast.")
    return " ".join(parts)


def build_prompt(facts):
    import json
    return ("Write 3 short sentences explaining this stock-model output for a student. "
            "Use ONLY the numbers in the JSON below, copied exactly (keep the sign of negative values). "
            "Do not add any other number, price, target or percentage. Do not give buy/sell advice, "
            "do not promise outcomes, say it is not a profit forecast.\n\nFACTS:\n"
            + json.dumps(facts, indent=1))


def _groq_complete(prompt):
    """Default LLM call, same client settings as ai.py. Returns text or raises."""
    import ai
    from groq import Groq
    model = ai.groq_model()
    client = Groq(api_key=os.environ["GROQ_API_KEY"], timeout=20, max_retries=1)
    extra = {"reasoning_effort": "low"} if model.startswith("openai/gpt-oss") else {}
    r = client.chat.completions.create(model=model, messages=[{"role": "user", "content": prompt}],
                                       max_tokens=300, temperature=0.2, **extra)
    return (r.choices[0].message.content or "").strip()


LABEL_VERIFIED = "all numbers verified"
LABEL_NO_KEY = "template explanation (no AI key configured)"
LABEL_ERROR = "template explanation (AI error, fell back)"
LABEL_FAILED = "template explanation (AI text failed verification)"


def generate_explanation(facts, llm=None):
    """llm: callable(prompt)->str. Default: Groq if GROQ_API_KEY is set, else none.
    Unverified AI text is never returned."""
    if llm is None and os.environ.get("GROQ_API_KEY"):
        llm = _groq_complete
    if llm is None:
        return _template_result(facts, "template", LABEL_NO_KEY)
    try:
        text = llm(build_prompt(facts))
    except Exception as e:  # provider errors are logged by type only
        log.warning("explainer LLM failed: %s", type(e).__name__)
        return _template_result(facts, "template", LABEL_ERROR)
    text = (text or "").strip()
    check = verify_explanation(text, facts) if text else {"ok": False, "unverified_numbers": [], "banned_phrases": []}
    if text and check["ok"]:
        return {"explanation": text, "explanation_source": "llm_verified", "label": LABEL_VERIFIED, "verification": check}
    res = _template_result(facts, "template", LABEL_FAILED)
    res["verification"] = {**check, "ai_text_rejected": True}
    return res


def _template_result(facts, source, label):
    text = template_explanation(facts)
    return {"explanation": text, "explanation_source": source, "label": label,
            "verification": {**verify_explanation(text, facts), "ai_text_rejected": False}}
