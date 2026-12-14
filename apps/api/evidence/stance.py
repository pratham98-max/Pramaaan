"""NLI-based and lexical fallback stance classification (supports/contradicts/related)."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Protocol

from apps.api.core.lang import WORD_RE
from apps.api.schemas.verify import EvidenceStance

_REFUTE_MARKERS = (
    "false",
    "fake",
    "misleading",
    "hoax",
    "debunk",
    "fabricated",
    "old photo",
    "altered",
    "not true",
    "untrue",
    "no evidence",
    "खोटे",
    "बनावट",
    "दिशाभूल",
    "झूठ",
    "फर्जी",
    "भ्रामक",
    "போலி",
    "தவறான",
    "ভুয়া",
    "মিথ্যা",
)
_SUPPORT_MARKERS = (
    "confirmed",
    "official",
    "announced",
    "verified",
    "credible",
    "corroborated",
    "true",
    "authentic",
    "अधिकृत",
    "जाहीर",
    "आधिकारिक",
    "सही",
)
# Refute words in a verdict only; a news story may report a scam or an incorrect bill.
_VERDICT_REFUTE_MARKERS = (*_REFUTE_MARKERS, "scam", "incorrect")
# Ratings that are affirmative as a whole ("Partly true" and "Not confirmed" are not).
_AFFIRMATIVE_RATINGS = frozenset((*_SUPPORT_MARKERS, "correct", "accurate"))
# Negations/denials: a lexical check cannot tell what they negate.
_DENIAL_CUES = frozenset(
    {
        "not",
        "no",
        "never",
        "denies",
        "denied",
        "deny",
        "rumour",
        "rumor",
        "नहीं",
        "नाही",
        "இல்லை",
        "না",
        "নয়",
    }
)
_STANCE_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "that",
        "this",
        "with",
        "from",
        "are",
        "was",
        "were",
        "has",
        "have",
        "had",
        "not",
        "but",
        "you",
        "your",
        "today",
        "news",
        "video",
        "photo",
        "image",
        "report",
        "reported",
        "says",
        "said",
        "share",
        "shared",
        "claim",
        "claims",
        "viral",
        "india",
        "after",
        "before",
        "near",
        "over",
        "into",
        "about",
        "here",
        "what",
        "when",
        "where",
        "who",
        "how",
        "new",
        "media",
        "social",
        "man",
        "woman",
        "men",
        "women",
        "people",
        "person",
        "case",
        "police",
        "state",
        "city",
        "country",
        "world",
        "public",
        "online",
        "internet",
        "post",
        "false",
        "fake",
        "falsely",
        "scripted",
        "altered",
        "out",
        "context",
        "old",
        "young",
        "first",
        "year",
        "years",
        "time",
        "day",
        "days",
        "month",
        "week",
        "make",
        "made",
        "shows",
        "show",
        "seen",
        "one",
        "two",
        "many",
        "being",
        "girl",
        "boy",
        "father",
        "mother",
    }
)


def _content_tokens(text: str) -> set[str]:
    return {
        t.lower()
        for t in WORD_RE.findall(text)
        if len(t) > 2 and t.lower() not in _STANCE_STOPWORDS
    }


def _markers_in(text: str, markers: tuple[str, ...]) -> set[str]:
    """Markers found in `text`; English ones must be whole words ("untrue" is not "true")."""
    lowered = text.lower()
    return {
        m for m in markers if (re.search(rf"\b{m}\b", lowered) if m.isascii() else m in lowered)
    }


def _cues(text: str) -> set[str]:
    words = {w.lower() for w in WORD_RE.findall(text)}
    return _markers_in(text, _REFUTE_MARKERS) | (words & _DENIAL_CUES)


class StanceClassifier(Protocol):
    """Protocol for claim-evidence stance classification."""

    def classify(
        self,
        claim: str,
        evidence_text: str,
        verdict_hint: str | None = None,
        source_type: str = "corpus",
    ) -> EvidenceStance:
        """Predict stance of `evidence_text` toward `claim`."""
        ...


class LexicalStanceClassifier:
    """Lightweight deterministic stance classifier using verdict hints and token overlap."""

    def classify(
        self,
        claim: str,
        evidence_text: str,
        verdict_hint: str | None = None,
        source_type: str = "corpus",
    ) -> EvidenceStance:
        """Classify stance without downloading large NLI weights."""
        claim_tokens = _content_tokens(claim)
        ev_tokens = _content_tokens(evidence_text)
        shared = claim_tokens & ev_tokens
        overlap = (len(shared) / max(1, len(claim_tokens))) if claim_tokens else 0.0
        jaccard = (len(shared) / max(1, len(claim_tokens | ev_tokens))) if shared else 0.0

        min_jaccard = 0.04 if (source_type == "factcheck_api" or len(claim_tokens) <= 3) else 0.08
        if overlap < 0.28 or jaccard < min_jaccard:
            return "unrelated"
        if len(claim_tokens) >= 4 and len(shared) < 2:
            return "unrelated"

        is_news = source_type == "news_api" or (source_type == "rss" and verdict_hint == "credible")
        if is_news:
            # A news story mentioning "fake" or "denies" is not a fact-check verdict.
            if _cues(claim) != _cues(evidence_text) or overlap < 0.25:
                return "related"
            return "supports"

        combined = f"{verdict_hint or ''} {evidence_text}"
        if _markers_in(combined, _VERDICT_REFUTE_MARKERS):
            return "contradicts"
        # A fact-checker repeats the claim it checks, so only its rating can affirm it.
        if source_type in ("factcheck_api", "rss"):
            affirms = (verdict_hint or "").strip(" .!।").lower() in _AFFIRMATIVE_RATINGS
        else:
            affirms = bool(_markers_in(combined, _SUPPORT_MARKERS))
        return "supports" if affirms and overlap >= 0.25 else "related"


# (premise, hypothesis) -> probabilities of "entailment", "neutral" and "contradiction".
NLIScorer = Callable[[str, str], dict[str, float]]


def _load_nli_scorer(model_name: str) -> NLIScorer:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, local_files_only=True)
    model.to(device).eval()
    labels = [str(model.config.id2label[i]).lower() for i in range(model.config.num_labels)]

    def score(premise: str, hypothesis: str) -> dict[str, float]:
        with torch.inference_mode():
            encoded = tokenizer(
                premise, hypothesis, truncation=True, max_length=512, return_tensors="pt"
            )
            probs = model(**encoded.to(device)).logits[0].softmax(-1).tolist()
        return dict(zip(labels, probs, strict=True))

    return score


class NLIStanceClassifier:
    """Multilingual NLI: the evidence is the premise, the post's claim the hypothesis.

    Not used by the API: it failed the gate in docs/results/stance_eval.json. Only
    ``ml.text.eval_evidence --stance`` runs it.
    """

    def __init__(self, model_name: str, scorer: NLIScorer | None = None) -> None:
        """Load the local model in `model_name`, unless a `scorer` is given."""
        self._scorer = scorer or _load_nli_scorer(model_name)
        self._lexical = LexicalStanceClassifier()

    def classify(
        self,
        claim: str,
        evidence_text: str,
        verdict_hint: str | None = None,
        source_type: str = "corpus",
    ) -> EvidenceStance:
        """Predict stance; live news that shares no words with the claim stays unrelated."""
        if (
            source_type in ("news_api", "rss")
            and self._lexical.classify(claim, evidence_text, verdict_hint, source_type)
            == "unrelated"
        ):
            return "unrelated"
        scores = self._scorer(evidence_text, claim)
        # A matched fact-check's premise is the claim it checked, so entailing it repeats it.
        if (
            source_type == "factcheck_api"
            and verdict_hint
            and _markers_in(verdict_hint, _REFUTE_MARKERS)
            and scores["entailment"] >= 0.5
        ):
            return "contradicts"
        if scores["contradiction"] >= 0.5:
            return "contradicts"
        if scores["entailment"] >= 0.5:
            return "supports"
        return "related"
