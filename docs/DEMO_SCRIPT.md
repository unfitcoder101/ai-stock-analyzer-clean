# Demo script (about 8 minutes)

Framing: **rigorous methodology, not new science.** The model does not beat a simple volatility rule, and the app says so.

Start: `cd backend && python3 -m uvicorn main:app --host 127.0.0.1 --port 8000` and in another terminal
`cd frontend && python3 -m http.server 5500 --bind 127.0.0.1`, then open http://127.0.0.1:5500

## Steps
1. **Open the page, search AAPL.** The header pill now says "Stock trend" (not the market regime). Say: "The verdict is a paper-trade rule, labelled not financial advice."
2. **Point at the verdict and the calibrated chance.** "This is the chance of finishing in the top 30% of the universe over 10 days. Random is 30%."
3. **Hover the ⓘ.** "It is not a profit forecast."
4. **Show the raw ML score vs the calibrated chance.** "The raw score is a ranking score centred near 0.5; calibration maps it to an honest frequency."
5. **Open the Model Evaluation tab (left menu) and show the reliability chart.** "Fitted on 2019-2024 out-of-sample scores, tested on 2025-2026 it never saw. Brier 0.2100 vs 0.2123 for always predicting the base rate: a very small gain."
6. **Show the explanation card and its badge** (rule-engine reasons sit below it). "The AI only sees a facts dict. Every number it writes is checked against those facts. If a check fails, or there is no key, you get a fixed template instead."
7. **Stay in the Model Evaluation tab and show the evidence card** ("Model-level evidence, same for every stock"; on each stock page there is only a one-line link to it). "Over 8 yearly tests this model ranked no better than a simple volatility rule (AUC 0.5553 vs 0.5667; ahead in 1 of 8 years)."
8. **Show the limitations box, point out "No entry because: ..." in the trade panel, then search RELIANCE.NS.** "Survivorship bias, bullish sample, only 8 folds, unvalidated keyword sentiment. Same pipeline works for NSE."

## Likely questions
1. **Why a top-30% ranking, not up/down?** It cancels market timing: the label asks whether a stock beats most other stocks that day, not whether the market rose.
2. **Why compare to a volatility rule?** Volatile stocks land in the top 30% more often just by moving more. If the model can't beat "pick the most volatile", it hasn't shown skill. It didn't (1 of 8 years).
3. **What does calibration mean?** Of the cases given 33%, about 33% should really end in the top 30%. Before calibration the raw scores did not behave that way (Brier 0.2458 vs 0.2123 constant).
4. **Isn't calibration an edge then?** No. Calibrated outputs span about 0.26 to 0.41: the signal is weak. It makes the number honest, not strong.
5. **What can the AI explainer guarantee?** That every number and percentage in the text matches a computed value, and no advice phrases appear. Offline test: 14/15 faithful texts accepted, 15/15 planted-problem texts caught.
6. **What can it not guarantee?** Meaning. Correct numbers can sit in a misleading sentence. The fixtures were written by me, so the rates are optimistic. It has not been tested against live LLM output.
7. **What is not proven?** Any trading edge, performance after costs and survivorship bias, behaviour in bear markets (only 2022 was negative), and the deployed model's exact calibration (calibrator fitted on walk-forward scores, not on the deployed bundle).
8. **What next?** Real news data to replace keyword sentiment, a longer and survivor-free history, and a held-out live paper-trading period.

Sources: `research/calibration/calibration_report.md`, `research/calibration/explainer_eval.md`, `docs/evidence.json`.
