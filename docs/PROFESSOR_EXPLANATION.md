# Synthetic Oracle: explanation for the viva

Framing: this is rigorous methodology, not new science. The project does not claim a trading edge. Our own tests show the model does not beat a simple volatility rule, and the application says so on screen.

## 1. What problem it solves

Most student stock-prediction projects show one accuracy number from one train/test split, never compare against a simple rule, and present a model score as if it were a probability. Those projects look good but cannot be defended. This project asks a narrower question and tries to answer it honestly: can a machine-learning ensemble rank stocks by how likely they are to finish in the top 30% of the universe over the next 10 trading days, and is it better than something trivial such as "pick the most volatile stocks"?

## 2. What the system does, step by step

1. It downloads price history for a universe of US and NSE stocks.
2. It computes 22 technical features per stock per day, such as RSI, distance from moving averages, volatility and breakout flags.
3. Five models (decision tree, random forest, logistic regression, XGBoost, gradient boosting) each output a score. The ensemble score is their average.
4. The label is relative: did this stock finish in the top 30% of all stocks that day by 10-day return? This removes market timing, because the whole market rising does not help.
5. A rule engine turns the score plus technical rules into a BUY, HOLD or SELL paper-trade verdict. It is labelled "not financial advice".
6. A calibrator converts the raw ensemble score into an honest probability.
7. An AI explainer writes a short explanation, but only from numbers the system computed, and a checker verifies the text before it is shown.
8. A Model Evaluation tab shows an evidence card and the reliability chart, each stock page links to it, and a limitations box shows the weaknesses, including the negative results. The rule statistics panels are labelled as in-sample and not evidence of an edge.

## 3. How it is tested

**Walk-forward testing.** I did not use one random split, because stock data is a time series and random splits leak the future into training. Instead there are 8 yearly folds: train on the past, test on the next year, repeat. The training labels are purged so no training label overlaps the test period.

**Baselines.** A model is only interesting if it beats something simple. I compared it with a volatility ranking (ATR percentage), 10-day momentum, a trend rule, and random scores. Volatility matters because volatile stocks reach the top 30% more often just by moving more.

**Costs.** For the long-only top-30% portfolio, rebalanced every 10 trading days, results are reported at 0, 20 and 40 basis points of trading cost, because a result that disappears after costs is not a result.

## 4. What calibration means, with one example

The ensemble outputs a number like 0.55. That looks like "55% chance" but it is not. It is only a ranking score. In the held-out window the raw scores were centred near 0.5 while the real rate of finishing in the top 30% is about 0.30.

Calibration fixes the meaning. I collected out-of-sample scores and what actually happened, and fitted an isotonic regression, which is a monotonic step function from score to observed frequency. Example from the reliability table: the raw scores in the 8th decile averaged 0.529, yet only 0.341 of those cases really finished in the top 30%. After calibration the same decile was predicted at 0.338 and observed at 0.338. That is what "honest" means here: a stated 34% chance really happened about 34% of the time. Random would be 30 in 100.

The split was chronological. The calibrator was fitted on 2019-01-01 to 2024-12-31 and evaluated on 2025-01-15 to 2026-10-02, after a 14-day gap, on 62,960 rows it never saw. The Brier score (lower is better) was 0.2458 for the raw score, 0.2100 calibrated, and 0.2123 for always predicting the base rate. So calibration made the number honest, and it is slightly better than the constant forecast, but only by 0.0024. Calibrated outputs ranged from 0.264 to 0.406, and 18.3% of them fell outside 25% to 35%. The signal is weak, and I say so.

A calibrated probability answers "chance of being in the top 30% over 10 days". It is not a forecast of profit.

## 5. How the AI explainer is checked

Language models can invent numbers. So the model is never given the raw page of data. It gets a small dictionary of facts: symbol, date, verdict, ensemble score, calibrated probability, and the top SHAP drivers. It is told to use only those numbers and give no advice.

Then a checker, written in plain Python, extracts every number from the text. Each number must match a fact, to the precision written in the text (so 33.1 can appear as 33.1 or 33, but not 33.9). Signs matter: a driver of -0.205 cannot be quoted as 0.205. The checker also rejects advice words such as "guaranteed", "risk-free" or "will rise".

If the text passes, it is shown with a badge, "all numbers verified". If it fails, or there is no API key, or the call errors, the user sees a fixed template built from the same facts, clearly labelled. Unverified AI text is never shown.

I tested this offline on 30 fixtures: 15 faithful texts and 15 with one planted problem (invented number, wrong rounding, flipped sign, advice phrase, extra percentage). The checker accepted 14 of 15 faithful texts and caught 15 of 15 bad ones. The one wrongly rejected text contained a derived number (a difference from the baseline), which is not in the facts, so the checker rejects it on purpose. Important limits: the checker verifies numbers and phrases, not meaning, and I wrote both the checker and the fixtures, so the rates are optimistic.

## 6. Results, including the negative result

From the 8 yearly walk-forward tests with the original label, the ensemble's mean AUC was 0.5553 against 0.5667 for the plain ATR-volatility baseline. The ensemble was ahead of that baseline in 1 of 8 years. So over 8 yearly tests the model ranked no better than a simple volatility rule.

I then tested whether the label itself was rewarding volatility. With a volatility-adjusted label, the ensemble's AUC was 0.5156 against 0.5178 for the best simple baseline, and its rank correlation was 0.0023 with a t-statistic of 0.27. That is statistically indistinguishable from zero.

For the long-only top-30% portfolio, annual returns at 0, 20 and 40 bps were 36.4%, 34.1% and 31.8% for the ensemble, 39.7%, 38.2% and 36.7% for the volatility rule, and 23.7%, 19.4% and 15.3% for random selection. Sharpe ratios at zero cost were 1.36 (ensemble), 1.35 (volatility), 1.34 (random) and 1.44 for the equal-weight universe. Maximum drawdown was -47% for the ensemble, -53% for the volatility rule and -26% for random. These returns are not evidence of skill: random selection also earned a lot in this strong market, and the equal-weight universe had a better Sharpe ratio than the ensemble.

The honest conclusion: the methodology is sound and reproducible, the model has not been shown to beat a simple rule, and calibration made the output honest rather than strong.

## 7. Limitations

- **Survivorship bias.** The stock universe was chosen from today's well-known names, so failed companies are missing. This inflates absolute returns.
- **Mostly bullish sample.** 2019 to 2026 was largely a rising market; only 2022 was clearly negative.
- **Only 8 folds.** Eight yearly tests are a small number of independent observations.
- **Calibration is approximate.** The calibrator is fitted on walk-forward out-of-sample scores, while the deployed model bundle may be a different fit.
- **Sentiment is unvalidated.** The sentiment score counts keywords in headlines and was never tested historically.
- **Checker and fixtures by the same author.** The explainer's catch rate is a sanity check, not an independent measurement.
- **Browser and live AI.** The page was loaded in a real headless Chrome with AAPL, NVDA and RELIANCE.NS and the probability, chart, evidence card, label and explanation were present. The live Groq model was checked on 3 symbols: the first run passed 0 of 3 because of a verifier gap (the model used a Unicode hyphen as a minus sign), which was fixed; after the fix 3 of 3 passed. Three texts is a small sample and model output varies between runs (see `research/calibration/explainer_eval.md`).

## 8. Next steps

1. Replace keyword sentiment with real news data and validate it historically.
2. Use a longer, survivor-free history that includes bear markets and delisted stocks.
3. Run a live paper-trading period that the model has never seen.
4. Test the explainer on real LLM output with an independent set of cases.

## 9. References

- Gu, Kelly and Xiu (2020), Empirical Asset Pricing via Machine Learning.
- Niculescu-Mizil and Caruana (2005), Predicting Good Probabilities with Supervised Learning.
- Lundberg and Lee (2017), A Unified Approach to Interpreting Model Predictions (SHAP).
- Harvey, Liu and Zhu (2016), ...and the Cross-Section of Expected Returns.
- Bailey, Borwein, Lopez de Prado and Zhu (2014), Pseudo-Mathematics and Financial Charlatanism.
- Es et al. (2023), RAGAS: Automated Evaluation of Retrieval Augmented Generation.
- Manakul, Liusie and Gales (2023), SelfCheckGPT: Zero-Resource Black-Box Hallucination Detection.
