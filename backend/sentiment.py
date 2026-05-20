"""
Sentiment service — runs on port 8001
Uses yfinance news + keyword scoring
No paid API needed
"""
from fastapi import FastAPI
import yfinance as yf
import re

app = FastAPI()

BULLISH_WORDS = [
    "surge", "soar", "rally", "jump", "gain", "rise", "bull",
    "beat", "strong", "growth", "profit", "record", "upgrade",
    "buy", "outperform", "positive", "up", "high", "boost",
    "expand", "win", "approve", "deal", "contract", "launch"
]

BEARISH_WORDS = [
    "fall", "drop", "plunge", "crash", "loss", "bear", "weak",
    "miss", "decline", "cut", "downgrade", "sell", "negative",
    "low", "down", "risk", "debt", "fraud", "probe", "fine",
    "lawsuit", "ban", "halt", "warn", "concern", "disappoint"
]

def score_text(text: str) -> float:
    """Score text from -1 (bearish) to +1 (bullish)."""
    if not text:
        return 0.0
    text_lower = text.lower()
    bull = sum(1 for w in BULLISH_WORDS if w in text_lower)
    bear = sum(1 for w in BEARISH_WORDS if w in text_lower)
    total = bull + bear
    if total == 0:
        return 0.0
    return round((bull - bear) / total, 3)

@app.get("/sentiment")
def get_sentiment(symbol: str = "AAPL"):
    try:
        ticker = yf.Ticker(symbol)
        news   = ticker.news or []
        if not news:
            return {"symbol": symbol, "score": 0.0, "articles": 0}
        scores = []
        for article in news[:10]:   # last 10 articles
            title   = article.get("title", "")
            summary = article.get("summary", "") or article.get("description", "")
            text    = f"{title} {summary}"
            s = score_text(text)
            scores.append(s)
        if not scores:
            return {"symbol": symbol, "score": 0.0, "articles": 0}
        avg_score = round(sum(scores) / len(scores), 3)
        return {
            "symbol":   symbol,
            "score":    avg_score,
            "articles": len(scores),
            "bullish":  sum(1 for s in scores if s > 0),
            "bearish":  sum(1 for s in scores if s < 0),
        }
    except Exception as e:
        return {"symbol": symbol, "score": 0.0, "error": str(e)}

@app.get("/health")
def health():
    return {"status": "ok", "service": "sentiment"}