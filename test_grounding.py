"""Tests use a fake model: no internet, no downloads.
They check the program's logic, not the real model's accuracy."""
import json
from pathlib import Path

from grounding import check, split_claims

DATA = json.loads(Path(__file__).with_name("examples.json").read_text(encoding="utf-8"))


def fake_model(premise, claim):
    entails = "unused items within 30 days" in claim and "within 30 days" in premise
    contradicts = "sale items" in claim and "Sale items cannot" in premise
    return {"entailment": float(entails), "contradiction": float(contradicts),
            "neutral": float(not entails and not contradicts)}


def test_three_examples():
    for case in DATA["cases"]:
        report = check(DATA["reference"], case["answer"], fake_model)
        assert report.verdict == case["expected"]


def test_wrong_number_blocks_support():
    def always_entails(premise, claim):
        return {"entailment": 0.99, "neutral": 0.01, "contradiction": 0.0}

    report = check("Returns are accepted within 30 days.",
                   "Returns are accepted within 60 days.", always_entails)
    assert report.verdict == "Not Supported"
    assert report.claims[0].reason == "number not found in evidence"


def test_compound_sentence_is_split():
    claims = split_claims("You can return items, and we also pay shipping.")
    assert claims == ["You can return items", "we also pay shipping"]
