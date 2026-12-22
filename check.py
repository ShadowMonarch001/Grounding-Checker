"""Command line entry point. With no arguments, runs the three examples."""
import argparse
import json
from pathlib import Path

from grounding import NLIModel, check


def show(report):
    print(f"Overall: {report.verdict}")
    for c in report.claims:
        print(f"  [{c.verdict}] {c.claim}")
        print(f"      reason:   {c.reason}")
        label = "evidence" if c.reason in ("entailed", "contradicted") else "closest text"
        print(f"      {label}: {c.evidence or 'none found'}")


def main():
    parser = argparse.ArgumentParser(description="Check an answer against a reference.")
    parser.add_argument("--reference", type=Path, help="text file with the policy")
    parser.add_argument("--answer", type=Path, help="text file with the AI answer")
    args = parser.parse_args()
    if bool(args.reference) != bool(args.answer):
        parser.error("use --reference and --answer together")

    model = NLIModel()
    if args.reference:
        show(check(args.reference.read_text(encoding="utf-8"),
                   args.answer.read_text(encoding="utf-8"), model))
        return

    data = json.loads(Path(__file__).with_name("examples.json").read_text(encoding="utf-8"))
    matched = 0
    for case in data["cases"]:
        print(f"\nAnswer: {case['answer']}")
        report = check(data["reference"], case["answer"], model)
        show(report)
        print(f"Expected: {case['expected']}")
        matched += report.verdict == case["expected"]
    print(f"\n{matched}/{len(data['cases'])} examples matched the expected verdict.")


if __name__ == "__main__":
    main()
