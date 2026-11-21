"""Offline evaluation of backend/explain_check.verify_explanation on 30 fixtures.
Run: python3 research/calibration/eval_explainer.py"""
import json, pathlib, sys, collections
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
from explain_check import verify_explanation

cases = json.loads((ROOT / "backend/tests/fixtures/explain_cases.json").read_text())
faith = [c for c in cases if c["label"] == "faithful"]
bad = [c for c in cases if c["label"] == "bad"]
res = {c["id"]: verify_explanation(c["text"], c["facts"]) for c in cases}
f_pass = [c for c in faith if res[c["id"]]["ok"]]
f_rej = [c for c in faith if not res[c["id"]]["ok"]]
b_caught = [c for c in bad if not res[c["id"]]["ok"]]
b_miss = [c for c in bad if res[c["id"]]["ok"]]
cat = collections.defaultdict(lambda: [0, 0])
for c in bad:
    cat[c["category"]][1] += 1
    cat[c["category"]][0] += (not res[c["id"]]["ok"])
L = ["# Explainer verifier evaluation", "",
     "Offline, 30 hand-written fixtures (`backend/tests/fixtures/explain_cases.json`): 15 faithful, 15 with one planted problem.",
     "Regenerate: `python3 research/calibration/eval_explainer.py`.", "",
     f"- Faithful texts accepted: **{len(f_pass)} / {len(faith)}**",
     f"- Bad texts caught: **{len(b_caught)} / {len(bad)}**", "",
     "| planted problem | caught |", "|---|---|"]
L += [f"| {k} | {v[0]} / {v[1]} |" for k, v in cat.items()]
L += ["", "## Failures"]
if not f_rej and not b_miss:
    L.append("None.")
for c in f_rej:
    L.append(f"- Faithful text #{c['id']} wrongly REJECTED: unverified={res[c['id']]['unverified_numbers']}, banned={res[c['id']]['banned_phrases']}. Text: \"{c['text']}\"")
for c in b_miss:
    L.append(f"- Bad text #{c['id']} ({c['category']}) MISSED. Text: \"{c['text']}\"")
L += ["", "## What this does and does not show",
      "- The verifier checks numbers (against the `facts` dict, to the precision written in the text) and a list of advice phrases. It does NOT check meaning: a sentence can use correct numbers and still be misleading.",
      "- It is deliberately conservative: a derived number (for example a difference from the baseline) is not in `facts`, so it is rejected and the deterministic template is shown instead. That is the cause of any wrongly rejected faithful text above; the fixture was kept rather than edited away.",
      "- Signed values must keep their sign: 'RSI contributes 0.331' is rejected when the fact is -0.331.",
      "- Spelled-out numbers are only caught when followed by 'percent'.",
      "- Fixtures were written by hand by the developer who also wrote the verifier, so the catch rate is an optimistic sanity check, not an independent measurement. Real LLM output has not been evaluated here (no key, offline).", ""]
out_p = ROOT / "research/calibration/explainer_eval.md"
old = out_p.read_text() if out_p.exists() else ""
live = old[old.index("## Live check"):] if "## Live check" in old else ""
out_p.write_text("\n".join(L) + ("\n" + live if live else ""))
print("faithful accepted", len(f_pass), "/", len(faith), "| bad caught", len(b_caught), "/", len(bad))
