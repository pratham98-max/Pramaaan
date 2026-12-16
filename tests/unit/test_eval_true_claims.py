"""True-claims summary: both misleading bands count, failed requests never count."""

from __future__ import annotations

from typing import Any

from ml.text.eval_true_claims import summarise


def _row(band: str, stances: tuple[str, ...] = ()) -> dict[str, Any]:
    return {
        "text": "t",
        "band": band,
        "score": 1,
        "publishers": ["P"] * len(stances),
        "stances": list(stances),
    }


def test_both_misleading_bands_count_and_ratings_are_counted() -> None:
    r = summarise(
        [
            _row("false", ("contradicts",)),
            _row("likely_false", ("related",)),
            _row("uncertain"),
            _row("credible", ("supports",)),
        ]
    )
    assert (r["claims"], r["called_misleading"], r["called_misleading_rate"]) == (4, 2, 0.5)
    assert (r["with_any_source"], r["with_a_rating"]) == (3, 2)


def test_failed_requests_are_reported_and_left_out_of_the_rate() -> None:
    r = summarise([_row("false"), _row("error"), _row("error")])
    assert (r["claims"], r["failed_requests"], r["called_misleading_rate"]) == (1, 2, 1.0)


def test_no_claims_gives_a_zero_rate() -> None:
    assert summarise([])["called_misleading_rate"] == 0.0
