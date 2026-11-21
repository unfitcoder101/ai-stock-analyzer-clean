import json
import pathlib

import pytest

import explain_check as ec

FIX = json.loads((pathlib.Path(__file__).parent / "fixtures/explain_cases.json").read_text())
FACTS = ec.build_facts("AAPL", "2026-11-14", 58.7, 0.331, "BUY",
                       {"momentum": 0.412, "dist_MA50": -0.205, "ADX": 0.087})
GOOD = "AAPL is BUY (a paper-trade rule). The calibrated chance is 33.1% over 10 trading days; the score is 58.7 out of 100."


class FakeLLM:
    def __init__(self, text=None, exc=None):
        self.text, self.exc, self.calls = text, exc, []

    def __call__(self, prompt):
        self.calls.append(prompt)
        if self.exc:
            raise self.exc
        return self.text


@pytest.fixture(autouse=True)
def no_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)


def test_faithful_text_passes_and_is_labelled_verified():
    r = ec.generate_explanation(FACTS, llm=FakeLLM(GOOD))
    assert r["explanation_source"] == "llm_verified" and r["explanation"] == GOOD
    assert r["verification"]["ok"] and r["label"] == "all numbers verified"


def test_invented_number_rejected_and_template_returned():
    bad = GOOD + " It also has a 12% chance of a loss."
    r = ec.generate_explanation(FACTS, llm=FakeLLM(bad))
    assert r["explanation_source"] == "template" and r["explanation"] != bad
    assert "12%" in r["verification"]["unverified_numbers"]
    assert r["label"] == "template explanation (AI text failed verification)"


def test_advice_phrase_rejected():
    r = ec.generate_explanation(FACTS, llm=FakeLLM(GOOD + " You should buy it, guaranteed."))
    assert r["explanation_source"] == "template"
    assert r["verification"]["banned_phrases"]


def test_no_key_gives_template():
    r = ec.generate_explanation(FACTS)
    assert r["explanation_source"] == "template"
    assert r["label"] == "template explanation (no AI key configured)"


def test_llm_exception_gives_template():
    r = ec.generate_explanation(FACTS, llm=FakeLLM(exc=RuntimeError("boom")))
    assert r["explanation_source"] == "template"
    assert "boom" not in json.dumps(r)
    assert r["label"] == "template explanation (AI error, fell back)"


def test_llm_prompt_only_contains_facts():
    llm = FakeLLM(GOOD)
    ec.generate_explanation(FACTS, llm=llm)
    assert "58.7" in llm.calls[0] and "AAPL" in llm.calls[0]


def test_template_passes_its_own_verifier():
    t = ec.template_explanation(FACTS)
    assert ec.verify_explanation(t, FACTS)["ok"], ec.verify_explanation(t, FACTS)
    no_cal = ec.build_facts("AAPL", "2026-11-14", 58.7, None, "HOLD", {})
    assert ec.verify_explanation(ec.template_explanation(no_cal), no_cal)["ok"]


def test_fixture_catch_rates():
    bad = [c for c in FIX if c["label"] == "bad"]
    good = [c for c in FIX if c["label"] == "faithful"]
    assert (len(good), len(bad)) == (15, 15)
    caught = sum(not ec.verify_explanation(c["text"], c["facts"])["ok"] for c in bad)
    passed = sum(ec.verify_explanation(c["text"], c["facts"])["ok"] for c in good)
    assert caught == 15 and passed >= 14


def test_unicode_minus_variants_keep_their_sign():
    # live model output used a non-breaking hyphen (U+2011) as the minus sign
    f = ec.build_facts("AAPL", "2026-11-14", 58.7, 0.331, "BUY", {"trend_score": -0.029})
    for minus in ["-", "‑", "−", "–"]:
        assert ec.verify_explanation(f"trend_score ({minus}0.029) and 33.1%", f)["ok"], minus
    assert not ec.verify_explanation("trend_score (0.029) and 33.1%", f)["ok"]
    # an en-dash range like 10-20 must not turn 20 into a negative number
    f2 = ec.build_facts("AAPL", "2026-11-14", 58.7, 0.331, "BUY", {})
    assert ec.extract_numbers("over 10–20 days", f2) == [("10", 10.0, 0), ("20", 20.0, 0)]
