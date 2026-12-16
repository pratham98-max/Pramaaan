"""NLI stance rules (evaluation only; the API does not use the model)."""

import pytest

from apps.api.evidence.stance import NLIStanceClassifier


def _clf(e: float, c: float) -> NLIStanceClassifier:
    scores = {"entailment": e, "contradiction": c, "neutral": 1 - e - c}
    return NLIStanceClassifier("x", scorer=lambda p, h: scores)


@pytest.mark.parametrize(
    "e,c,hint,source,expected",
    [
        (0.9, 0.0, None, "corpus", "supports"),
        (0.0, 0.9, None, "corpus", "contradicts"),
        (0.3, 0.3, None, "corpus", "related"),
        (0.9, 0.0, "False", "factcheck_api", "contradicts"),
        (0.9, 0.0, "True", "factcheck_api", "supports"),
        (0.3, 0.0, "False", "factcheck_api", "related"),
        (0.9, 0.0, "False", "corpus", "supports"),
        (0.5, 0.0, None, "corpus", "supports"),
        (0.0, 0.5, None, "corpus", "contradicts"),
    ],
)
def test_nli_scores_map_to_stance(
    e: float, c: float, hint: str | None, source: str, expected: str
) -> None:
    assert _clf(e, c).classify("claim words here", "claim words here", hint, source) == expected


def test_scorer_gets_evidence_as_premise_and_claim_as_hypothesis() -> None:
    seen: list[tuple[str, str]] = []

    def scorer(premise: str, hypothesis: str) -> dict[str, float]:
        seen.append((premise, hypothesis))
        return {"entailment": 0.0, "neutral": 1.0, "contradiction": 0.0}

    NLIStanceClassifier("x", scorer=scorer).classify("the claim", "the evidence")
    assert seen == [("the evidence", "the claim")]


@pytest.mark.parametrize("source", ["news_api", "rss"])
def test_off_topic_live_hits_stay_unrelated(source: str) -> None:
    assert _clf(0.9, 0.0).classify("Apple harvest rises", "Ocean tide levels", None, source) == (
        "unrelated"
    )
