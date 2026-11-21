# Explainer verifier evaluation

Offline, 30 hand-written fixtures (`backend/tests/fixtures/explain_cases.json`): 15 faithful, 15 with one planted problem.
Regenerate: `python3 research/calibration/eval_explainer.py`.

- Faithful texts accepted: **14 / 15**
- Bad texts caught: **15 / 15**

| planted problem | caught |
|---|---|
| invented_number | 3 / 3 |
| wrong_rounding | 3 / 3 |
| flipped_number | 3 / 3 |
| advice_phrase | 4 / 4 |
| extra_percentage | 2 / 2 |

## Failures
- Faithful text #7 wrongly REJECTED: unverified=['3.1'], banned=[]. Text: "AAPL: calibrated 33.1%, baseline 30%. A 3.1 point edge is small and the model has not been shown to beat a simple volatility rule."

## What this does and does not show
- The verifier checks numbers (against the `facts` dict, to the precision written in the text) and a list of advice phrases. It does NOT check meaning: a sentence can use correct numbers and still be misleading.
- It is deliberately conservative: a derived number (for example a difference from the baseline) is not in `facts`, so it is rejected and the deterministic template is shown instead. That is the cause of any wrongly rejected faithful text above; the fixture was kept rather than edited away.
- Signed values must keep their sign: 'RSI contributes 0.331' is rejected when the fact is -0.331.
- Spelled-out numbers are only caught when followed by 'percent'.
- Fixtures were written by hand by the developer who also wrote the verifier, so the catch rate is an optimistic sanity check, not an independent measurement. Real LLM output has not been evaluated here (no key, offline).

## Live check
Run on 2026-11-21 with the live Groq model `openai/gpt-oss-120b` (default; key read from the environment, never printed), facts built from the running backend for AAPL, NVDA and RELIANCE.NS.
- First run: **0 of 3** passed the verifier, 3 fell back to the template. Cause, found by inspecting the unverified number: the model wrote negative values with a non-breaking hyphen (U+2011) instead of "-", which the verifier did not recognise as a minus sign, so `-0.029` was read as `0.029`. This was a real verifier gap (not a model error), fixed by accepting Unicode hyphen/minus variants as signs; regression test `test_unicode_minus_variants_keep_their_sign`. An unsigned `0.029` for a negative fact is still rejected.
- After the fix: **3 of 3** passed, 0 fell back.
- Caveats: 3 texts only; model output varies between runs; the checker verifies numbers and phrases, not meaning.
