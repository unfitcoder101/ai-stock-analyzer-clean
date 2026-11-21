import json
import pathlib

from fastapi.testclient import TestClient

ROOT = pathlib.Path(__file__).resolve().parents[2]
EV = json.loads((ROOT / "docs/evidence.json").read_text(encoding="utf-8"))


def _leaves(node):
    if isinstance(node, dict):
        if "value" in node and "source_file" in node:
            yield node
        else:
            for v in node.values():
                yield from _leaves(v)


def test_every_number_matches_its_source_file():
    leaves = list(_leaves(EV))
    assert len(leaves) >= 20
    for leaf in leaves:
        src = ROOT / leaf["source_file"]
        text = src.read_text(encoding="utf-8").replace("−", "-")
        if leaf["source_file"].endswith(".json"):
            assert json.loads(text)[leaf["source_text"]] == leaf["value"]
            continue
        vals = leaf["value"] if isinstance(leaf["value"], list) else [leaf["value"]]
        for v in vals:
            if isinstance(v, str):
                assert v in text, (leaf, v)
            elif float(v).is_integer():
                assert f"{int(v)}" in text, (leaf, v)
            else:
                assert f"{v}" in text, (leaf, v)


def test_evidence_endpoint_get_only_and_headline():
    import main
    c = TestClient(main.app)
    r = c.get("/evidence")
    assert r.status_code == 200
    assert "no better than a simple volatility rule" in r.json()["headline"]
    assert c.post("/evidence").status_code == 405
