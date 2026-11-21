import os
import logging

log = logging.getLogger(__name__)

# Model must be one the key's Groq project can access (console.groq.com/docs/models).
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"


def groq_model():
    return os.environ.get("GROQ_MODEL", DEFAULT_GROQ_MODEL)


def _format_facts(facts):
    lines = []
    for k, v in (facts or {}).items():
        if v is None:
            lines.append(f"- {k}: unavailable")
        else:
            lines.append(f"- {k}: {v}")
    return "\n".join(lines)


def analyze_stock_ai(symbol, trend, rsi, prediction, confidence, facts=None):
    """Return a short Groq-written narrative, or None when unavailable.

    The model only sees values computed by this server (passed in `facts`) and is
    told not to add any other numbers. Provider errors are logged by type only and
    never returned to the client, so key/quota details cannot leak.
    """
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        return None
    model = groq_model()
    prompt = f"""You write a 3-sentence educational summary for a stock-analysis dashboard.
Use ONLY the facts listed below. Do not add prices, fundamentals, news, targets or any
number that is not in the list. If a fact is "unavailable", do not guess it.
The composite score is a heuristic ranking score from 0 to 100; it is NOT a probability
and NOT an expected return. Do not promise returns and do not give personal investment advice.
Mention one risk.

Facts:
- symbol: {symbol}
- trend (MA20 vs MA50): {trend}
- RSI(14): {rsi}
- rule-engine verdict: {prediction}
- composite score (0-100, heuristic): {confidence}
{_format_facts(facts)}"""
    try:
        from groq import Groq
        client = Groq(api_key=api_key, timeout=20, max_retries=1)
        extra = {"reasoning_effort": "low"} if model.startswith("openai/gpt-oss") else {}
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=300,
            temperature=0.2,
            **extra,
        )
        text = (response.choices[0].message.content or "").strip()
        return text or None

    except Exception as e:
        log.warning("Groq narrative failed (%s): %s", model, type(e).__name__)
        return None
