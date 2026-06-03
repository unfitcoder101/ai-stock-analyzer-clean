import gspread
from google.oauth2.service_account import Credentials
import requests
from datetime import datetime
import time

# ── CONFIG ──────────────────────────────────────────────────────
SHEET_NAME = "Synthetic Oracle Paper Trades"
BACKEND    = "http://localhost:8000"
CREDS_FILE = "google_creds.json"
CAPITAL    = 100000
RISK_PER_TRADE = 2000

# ── CONNECT ─────────────────────────────────────────────────────
def get_sheet():
    scopes = [
        "https://spreadsheets.google.com/feeds",
        "https://www.googleapis.com/auth/drive"
    ]
    creds  = Credentials.from_service_account_file(CREDS_FILE, scopes=scopes)
    client = gspread.authorize(creds)
    return client.open(SHEET_NAME)

# ── MORNING SCAN ─────────────────────────────────────────────────
def run_morning_scan():
    print("⏳ Running morning scan (2-3 min)...")
    res = requests.get(f"{BACKEND}/morning-scan", timeout=300)
    return res.json()

# ── PREDICT ──────────────────────────────────────────────────────
def run_predict(symbol):
    try:
        res = requests.get(f"{BACKEND}/predict?symbol={symbol}&track=false", timeout=60)
        return res.json()
    except:
        return None

# ── FILTER CANDIDATES ────────────────────────────────────────────
def filter_candidates(scan_data):
    candidates = scan_data.get("candidates", [])
    filtered   = []
    seen       = set()
    for c in candidates:
        sym = c["symbol"]
        if sym in seen: continue
        seen.add(sym)
        if not c.get("stage2"): continue
        trend = int(c.get("trend", "0/9").split("/")[0])
        if trend < 7: continue
        if c.get("adx", 0) > 55: continue
        if c.get("rsi", 50) > 78: continue
        if c.get("score", 0) < 10: continue
        if c.get("rsi", 50) == 0: continue   # corrupt row skip
        filtered.append(c)
    return filtered[:15]

# ── CALCULATE TRADE PLAN ─────────────────────────────────────────
def calc_trade_plan(p, c):
    price = p.get("price", 0)
    if not price or price == 0:
        return "-", "-", "-", "-", 0, 0

    entry   = round(price, 2)
    stop    = round(entry * 0.92, 2)   # 8% hard stop — O'Neil rule
    target  = round(entry * 1.16, 2)   # 2R = 16% target
    risk    = entry - stop
    rr      = "2.0:1"
    shares  = int(RISK_PER_TRADE / risk) if risk > 0 else 0
    capital = round(shares * entry, 0)

    return entry, stop, target, rr, shares, capital

# ── SETUP TYPE ───────────────────────────────────────────────────
def get_setup(c, p):
    davey = p.get("davey_signals", {})
    if c.get("darvas") or davey.get("darvas_breakout_up"):
        return "Darvas Box Breakout"
    if c.get("breakout52w") or davey.get("breakout_52w"):
        return "52W High Breakout"
    if c.get("vcp") or davey.get("vcp_setup"):
        return "VCP Breakout"
    if c.get("livermore") or davey.get("livermore_breakout"):
        return "Livermore Pivot"
    if davey.get("triple_screen_buy"):
        return "Elder Triple Screen"
    return "Stage 2 Trend"

# ── WHY BUY / WHY NOT ────────────────────────────────────────────
def get_reasons(p):
    signals = p.get("signals", [])
    davey   = p.get("davey_signals", {})

    bullish_keywords = ["✅","BUY","Bullish","Stage 2","Breakout","⭐","VCP",
                        "Livermore","Cup","Darvas","52-Week","Elder","Triple",
                        "Accumulation","Leader","Momentum Positive"]
    bearish_keywords = ["⛔","SELL","Stage 4","Distribution","Bear","Declining",
                        "Danger","Warning","Exhausted","Overbought","Avoid",
                        "FAILED","Never Buy"]

    why_buy  = [s for s in signals if any(k in s for k in bullish_keywords)][:4]
    why_not  = [s for s in signals if any(k in s for k in bearish_keywords)][:3]

    risks = []
    if davey.get("market_top_warning"):    risks.append("Market Top Warning")
    if davey.get("adx_zone") == "EXHAUSTED": risks.append("ADX Exhausted")
    if davey.get("weinstein_stage4"):      risks.append("Stage 4 — NEVER BUY")
    if p.get("davey_signals",{}).get("rsi",0) > 75: risks.append("RSI Overbought")
    why_not += risks

    return " | ".join(why_buy) or "Technical setup", " | ".join(why_not) or "✅ Clean setup"

# ── TAB 1: DAILY SCAN ────────────────────────────────────────────
def update_daily_scan(sheet, scan_data, candidates, predict_results):
    print("📊 Filling Daily Scan tab...")
    ws = sheet.worksheet("Daily Scan")
    ws.clear()
    today = datetime.now().strftime("%d %b %Y %H:%M")

    # Title rows
    ws.update("A1", [[f"🔍 Synthetic Oracle — Daily Scan — {today}"]])
    ws.update("A2", [[
        f"Scanned: {scan_data['scanned']} | "
        f"Found: {scan_data['found']} | "
        f"Shortlisted: {len(candidates)} | "
        f"Capital: ₹{CAPITAL:,}"
    ]])
    ws.update("A3", [[""]])

    headers = [
        "Date","Symbol","Score","Trend","Stage2","VCP","Darvas","Livermore",
        "RSI","ADX","Prediction","Confidence","A+ Score",
        "Entry","Stop Loss","Target","R:R","Shares","Capital",
        "Setup Type","WHY BUY","WHY NOT (Risks)","Action"
    ]
    ws.update("A4", [headers])

    rows = []
    for c in candidates:
        sym = c["symbol"]
        p   = predict_results.get(sym, {})
        if not p: continue

        prediction  = p.get("prediction", "N/A")
        confidence  = p.get("confidence", 0)
        a_plus      = p.get("a_plus_score", 0)
        entry, stop, target, rr, shares, capital = calc_trade_plan(p, c)
        setup   = get_setup(c, p)
        why_buy, why_not = get_reasons(p)

        if prediction == "BUY" and confidence > 60 and a_plus >= 5:
            action = "🟢 BUY NOW"
        elif prediction == "BUY" or (a_plus >= 4 and confidence > 50):
            action = "🟡 WATCH"
        elif entry != "-":
            action = "🟠 SETUP READY"
        else:
            action = "⚪ SKIP"

        rows.append([
            today,
            sym,
            c.get("score", 0),
            c.get("trend", ""),
            "✅" if c.get("stage2") else "❌",
            "✅" if c.get("vcp") else "—",
            "✅" if c.get("darvas") else "—",
            "✅" if c.get("livermore") else "—",
            round(p.get("davey_signals", {}).get("rsi", 0), 1),
            round(p.get("davey_signals", {}).get("adx", 0), 1),
            prediction,
            f"{confidence:.1f}%",
            f"{a_plus}/10",
            entry,
            stop,
            target,
            rr,
            shares,
            capital,
            setup,
            why_buy,
            why_not,
            action
        ])

    if rows:
        ws.update("A5", rows)
    print(f"   ✅ {len(rows)} stocks filled in Daily Scan")

# ── TAB 2: TRADE LOG ─────────────────────────────────────────────
def setup_trade_log(sheet):
    print("📝 Setting up Trade Log tab...")
    ws = sheet.worksheet("Trade Log")
    existing = ws.get_all_values()
    if not existing or len(existing) == 0 or len(existing[0]) == 0 or existing[0][0] != "Date Entered":
        headers = [
            "Date Entered","Symbol","Entry Price","Stop Loss","Target",
            "Shares","Capital Used","Setup Type","Confidence","A+ Score",
            "WHY I TOOK THIS","WHY I ALMOST SKIPPED",
            "Market Condition","Nifty/SPX Direction",
            "Date Exited","Exit Price","Exit Reason",
            "P&L ₹","P&L %","Result"
        ]
        ws.update("A1", [headers])
        print("   ✅ Trade Log headers created")
    else:
        print("   ✅ Trade Log already has data")

# ── TAB 3: PERFORMANCE ───────────────────────────────────────────
def setup_performance(sheet):
    print("📈 Setting up Performance tab...")
    ws = sheet.worksheet("Performance")
    ws.clear()
    ws.update("A1", [["🏆 Synthetic Oracle — Performance Dashboard"]])
    ws.update("A2", [[f"Last updated: {datetime.now().strftime('%d %b %Y %H:%M')}"]])
    ws.update("A4", [["Metric", "Value", "Target", "Status"]])
    ws.update("A5", [
        ["Total Trades",       "=COUNTA('Trade Log'!A2:A1000)",          "",       ""],
        ["Winning Trades",     "=COUNTIF('Trade Log'!T2:T1000,\"WIN\")",  "",       ""],
        ["Losing Trades",      "=COUNTIF('Trade Log'!T2:T1000,\"LOSS\")", "",       ""],
        ["Win Rate %",         "=IFERROR(B6/B5*100,0)&\"%\"",             ">55%",   "=IF(B6/B5*100>55,\"✅ GOOD\",\"❌ IMPROVE\")"],
        ["Total P&L ₹",        "=SUM('Trade Log'!R2:R1000)",              ">0",     "=IF(B9>0,\"✅ PROFIT\",\"❌ LOSS\")"],
        ["Average Win ₹",      "=IFERROR(AVERAGEIF('Trade Log'!T2:T1000,\"WIN\",'Trade Log'!R2:R1000),0)", "", ""],
        ["Average Loss ₹",     "=IFERROR(AVERAGEIF('Trade Log'!T2:T1000,\"LOSS\",'Trade Log'!R2:R1000),0)", "", ""],
        ["Profit Factor",      "=IFERROR(ABS(B10/B11),0)",                ">1.5",   "=IF(B12>1.5,\"✅ GOOD\",\"❌ IMPROVE\")"],
        ["Best Trade ₹",       "=IFERROR(MAX('Trade Log'!R2:R1000),0)",   "",       ""],
        ["Worst Trade ₹",      "=IFERROR(MIN('Trade Log'!R2:R1000),0)",   "",       ""],
        ["Avg Hold Days",      "=IFERROR(AVERAGE('Trade Log'!Q2:Q1000),0)","5-15 days",""],
        ["Capital Deployed ₹", "=SUM('Trade Log'!G2:G1000)",              "",       ""],
        ["Return %",           "=IFERROR(B9/100000*100,0)&\"%\"",         "",       ""],
    ])
    print("   ✅ Performance tab created")

# ── TAB 4: CHART NOTES ───────────────────────────────────────────
def setup_chart_notes(sheet):
    print("📉 Setting up Chart Notes tab...")
    ws = sheet.worksheet("Chart Notes")
    existing = ws.get_all_values()
    if not existing or len(existing) < 1 or (existing[0] and existing[0][0] != "Date"):
        headers = [
            "Date","Symbol",
            "Price Above All MAs?","All MAs Pointing Up?",
            "Tight Base (2-4 weeks)?","Volume Drying in Base?",
            "Volume on Breakout (1.5x)?","Weekly Trend (BULL/BEAR)",
            "Earnings Next 2 Weeks?","Earnings Date",
            "Nifty/SPX Above 200MA?","Sector Trend (UP/DOWN)",
            "Chart Pattern","Final Verdict","Reason"
        ]
        ws.update("A1", [headers])
        print("   ✅ Chart Notes headers created")
    else:
        print("   ✅ Chart Notes already has data")

# ── TAB 5: WEEKLY REVIEW ─────────────────────────────────────────
def setup_weekly_review(sheet):
    print("📆 Setting up Weekly Review tab...")
    ws = sheet.worksheet("Weekly Review")
    existing = ws.get_all_values()
    if not existing or len(existing) < 1 or (existing[0] and existing[0][0] != "Week"):
        headers = [
            "Week","Date Range","Trades Taken","Winners","Losers",
            "Win Rate %","P&L This Week ₹","Best Trade","Worst Trade",
            "What Worked","What Failed","Market Condition",
            "Changes Next Week","Stocks to Watch Next Week"
        ]
        ws.update("A1", [headers])
        print("   ✅ Weekly Review headers created")
    else:
        print("   ✅ Weekly Review already has data")

# ── MAIN ─────────────────────────────────────────────────────────
def main():
    print("")
    print("🚀 Synthetic Oracle — Sheets Sync")
    print("=" * 40)

    sheet = get_sheet()
    print("✅ Connected to Google Sheet")

    scan_data  = run_morning_scan()
    candidates = filter_candidates(scan_data)
    print(f"✅ {len(candidates)} candidates shortlisted from {scan_data['scanned']} scanned")

    predict_results = {}
    for i, c in enumerate(candidates):
        sym = c["symbol"]
        print(f"   [{i+1}/{len(candidates)}] Analyzing {sym}...")
        result = run_predict(sym)
        if result and "error" not in result:
            predict_results[sym] = result
        time.sleep(0.5)

    update_daily_scan(sheet, scan_data, candidates, predict_results)
    setup_trade_log(sheet)
    setup_performance(sheet)
    setup_chart_notes(sheet)
    setup_weekly_review(sheet)

    print("")
    print("=" * 40)
    print("✅ DONE — Open your Google Sheet now")
    print("   Daily Scan tab is fully filled")
    print("   Look at Action column for BUY/WATCH/SKIP")
    print("=" * 40)

if __name__ == "__main__":
    main()
