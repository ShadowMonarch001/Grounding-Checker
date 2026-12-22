# Grounding Checker

Checks whether each claim in an AI answer is supported by a reference document.
It runs locally, with no paid API or API key.

## Setup (Python 3.10+)

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
python check.py                # runs the three examples
python check.py --reference policy.txt --answer answer.txt
pytest                         # no model or internet needed
```

The first `check.py` run downloads the model (about 369 MB of weights).

## How it works

1. Split the answer into claims with simple rules.
2. Rank reference sentences with TF-IDF.
3. Ask a DeBERTa NLI model whether the text entails or contradicts each claim
   (`MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`).
4. A claim with a number missing from the evidence is never Supported.
5. All claims supported: Supported. None: Not Supported. Mixed: Partially Supported.

## Sample output

Reference: "Customers can return unused items within 30 days. Refunds are issued
to the original payment method. Sale items cannot be returned."

```text
Answer: You can return unused items within 30 days. We also pay return shipping.
Overall: Partially Supported
  [Supported] You can return unused items within 30 days
      reason:   entailed
      evidence: Customers can return unused items within 30 days.
  [Not Supported] We also pay return shipping
      reason:   not mentioned
      closest text: Customers can return unused items within 30 days.
Expected: Partially Supported

3/3 examples matched the expected verdict.
```

Two extra checks against the same reference:

| Answer | Verdict |
|---|---|
| You can send back unused items within a month. | Supported |
| You can get your money back within a month. | Not Supported (not mentioned) |

## Testing

`pytest` uses a fake model, so it tests the program's logic only.
`python check.py` checks the examples against the real model.

## Limitations

- A few examples passing does not show how accurate the checker is.
- Rule-based splitting misses some compound claims.
- The number check ignores number words ("thirty") and units (30 days vs 30 weeks).
- Exceptions spread across distant sentences can be missed.
- English only. The 0.7 threshold is not tuned.

## One thing I'd change

Build a labelled set of 30-50 policy claims, including exceptions and
paraphrases, and use it to tune the threshold and measure errors.

## How it was built

The code was written with Claude. I installed it, ran it locally and checked
the outputs.
