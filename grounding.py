"""Check each claim in an answer against a reference document."""
import re
from typing import Literal

from pydantic import BaseModel
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

MODEL_NAME = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
THRESHOLD = 0.7        # starting value, not tuned on data
TOP_K = 3
SHORT_DOCUMENT = 30    # below this, check every sentence


class ClaimResult(BaseModel):
    claim: str
    verdict: Literal["Supported", "Not Supported"]
    reason: str
    evidence: str | None


class Report(BaseModel):
    verdict: Literal["Supported", "Partially Supported", "Not Supported"]
    claims: list[ClaimResult]


def split_sentences(text):
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [p.strip(" -*\t") for p in parts if p.strip(" -*\t")]


def split_claims(answer):
    """Split on sentences, semicolons, and 'and/but' before a new subject."""
    joiner = r";\s*|,?\s+(?:and|but)\s+(?:also\s+)?(?=(?:we|you|they|it|the)\b)"
    claims = []
    for sentence in split_sentences(answer):
        claims += [c.strip(" .") for c in re.split(joiner, sentence) if c.strip(" .")]
    return claims


def numbers(text):
    return {n.replace(",", "") for n in re.findall(r"\d+(?:[.,]\d+)*", text)}


class NLIModel:
    """Local DeBERTa model. Downloads on first use, then loads from cache."""

    def __init__(self, name=MODEL_NAME):
        # Imported here so tests do not need torch or the model.
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSequenceClassification.from_pretrained(name)
        self.model.eval()

    def __call__(self, premise, hypothesis):
        """Return probabilities for entailment, neutral and contradiction."""
        import torch
        inputs = self.tokenizer(premise, hypothesis, return_tensors="pt",
                                truncation=True, max_length=512)
        with torch.no_grad():
            probs = self.model(**inputs).logits.softmax(-1)[0].tolist()
        return {self.model.config.id2label[i].lower(): p for i, p in enumerate(probs)}


def check_claim(claim, sentences, model):
    matrix = TfidfVectorizer().fit_transform(sentences + [claim])
    similarity = cosine_similarity(matrix[-1], matrix[:-1])[0]
    ranked = sorted(range(len(sentences)), key=lambda i: -similarity[i])
    related = [i for i in ranked[:TOP_K] if similarity[i] > 0]

    pool = range(len(sentences)) if len(sentences) < SHORT_DOCUMENT else ranked[:TOP_K]
    candidates = [(sentences[i], i in related) for i in pool]
    if len(related) > 1:  # catches conditions spread over several sentences
        candidates.append((" ".join(sentences[i] for i in sorted(related)), True))

    scored = [(text, is_related, model(text, claim)) for text, is_related in candidates]

    # Only related text may contradict: unrelated text gives false alarms.
    against_text, against = max(
        ((t, s["contradiction"]) for t, r, s in scored if r),
        key=lambda x: x[1], default=(None, 0.0))
    entailing = [(t, s["entailment"]) for t, _, s in scored
                 if s["entailment"] >= THRESHOLD]
    with_numbers = [x for x in entailing if numbers(claim) <= numbers(x[0])]
    support_text, support = max(with_numbers, key=lambda x: x[1], default=(None, 0.0))

    def result(verdict, reason, evidence):
        return ClaimResult(claim=claim, verdict=verdict, reason=reason, evidence=evidence)

    if against >= THRESHOLD and against > support:
        return result("Not Supported", "contradicted", against_text)
    if support_text:
        return result("Supported", "entailed", support_text)
    closest = sentences[related[0]] if related else None
    if entailing:
        return result("Not Supported", "number not found in evidence", closest)
    return result("Not Supported", "not mentioned", closest)


def check(reference, answer, model):
    sentences, claims = split_sentences(reference), split_claims(answer)
    if not sentences or not claims:
        raise ValueError("Reference and answer must both contain text.")
    results = [check_claim(c, sentences, model) for c in claims]
    supported = sum(r.verdict == "Supported" for r in results)
    if supported == len(results):
        verdict = "Supported"
    elif supported:
        verdict = "Partially Supported"
    else:
        verdict = "Not Supported"
    return Report(verdict=verdict, claims=results)
