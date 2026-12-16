"""SHAP's sub-word scores are summed onto whole words before the faithfulness check."""

from __future__ import annotations

from apps.api.schemas.verify import TokenHighlight
from ml.explain.compare_xlmr import to_words


def test_pieces_are_summed_onto_the_word_they_overlap() -> None:
    text = "Government denies rumour"
    pieces = [
        TokenHighlight(token="Gov", weight=0.2, start=0, end=3),
        TokenHighlight(token="ernment", weight=0.3, start=3, end=10),
        TokenHighlight(token="rumour", weight=-0.1, start=18, end=24),
    ]
    words = to_words(text, pieces)
    assert [(w.token, w.start, w.end) for w in words] == [("Government", 0, 10), ("rumour", 18, 24)]
    assert words[0].weight == 1.0 and words[1].weight == -0.2
