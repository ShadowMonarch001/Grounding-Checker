# Grounding Checker

Checks whether each claim in an AI answer is supported by a reference document.
Runs locally, with no API key.

## Setup (Python 3.10+)

    python -m venv .venv
    source .venv/bin/activate      # Windows: .venv\Scripts\activate
    pip install -r requirements.txt

## Run

    python check.py                # runs the three examples
    python check.py --reference policy.txt --answer answer.txt
    pytest                         # no model or internet needed

The first `check.py` run downloads the model and needs internet.

## How it works

1. Split the answer into claims with simple rules.
2. Rank reference sentences with TF-IDF.
3. Ask a DeBERTa NLI model whether the text entails or contradicts each claim.
4. A claim with a number missing from the evidence is never Supported.
5. All claims supported: Supported. None: Not Supported. Mixed: Partially Supported.

## Testing

`pytest` uses a fake model, so it tests the logic only.
`python check.py` is the check against the real model.

## Limitations

- Rule-based splitting misses some compound claims.
- The number check ignores number words ("thirty") and units (30 days vs 30 weeks).
- Exceptions spread across distant sentences can be missed.
- English only. The 0.7 threshold is not tuned.

## One thing I'd change

Build a labelled set of 30-50 policy claims, including exceptions and
paraphrases, and use it to tune the threshold and measure errors.

Built with AI assistance.
