"""The comparison document is built from the result JSONs alone."""

from __future__ import annotations

from typing import Any

from ml.text.compare import render
from ml.text.dataset import TextRecord
from ml.text.train import _xfact_support


def _payload(val_f1: float, test_f1: float, real_flagged: int) -> dict[str, Any]:
    def scores(f1: float, support: int) -> dict[str, Any]:
        matrix = [[10 - real_flagged, real_flagged], [4, 6]]
        return {"support": support, "macro_f1": f1, "confusion_matrix": matrix}

    return {
        "git_sha": "abc1234",
        "train_count": 111,
        "val_count": 22,
        "test_count": 20,
        "val_mean_lang_f1": val_f1,
        "test_mean_lang_f1": test_f1,
        "temperature": 1.0,
        "ece_calibrated": 0.01,
        "train_seconds": 5,
        "val_metrics_by_lang": {"overall": scores(val_f1, 22), "pt": scores(val_f1, 22)},
        "metrics_by_lang": {"overall": scores(test_f1, 20), "pt": scores(test_f1, 20)},
        "xfact_fake_recall": {"overall": 0.5, "mr": 0.5},
        "xfact_support": {"mr": [3, 87]},
    }


def test_doc_picks_winner_by_val_and_reads_counts_from_json() -> None:
    doc = render(
        {
            "TF-IDF + LR": _payload(0.50, 0.58, 4),
            "MuRIL": _payload(0.33, 0.33, 0),
            "XLM-RoBERTa": _payload(0.55, 0.57, 3),
        }
    )
    assert "XLM-RoBERTa wins on val (0.550)" in doc
    assert "It will not be wired into the app" in doc
    assert "| Test real claims flagged misleading | 0.400 | 0.000 | 0.300 |" in doc
    assert "111 X-Fact claims in pt" in doc
    assert "| mr | 87 | 0.500 |" in doc
    assert "Credible claims in these sets: 3." in doc
    assert "(0.570) is no better than TF-IDF's (0.580)" in doc
    assert "abc1234" in doc


def test_xfact_support_counts_both_labels_per_language() -> None:
    rows = [TextRecord(str(i), "mr", int(i > 0), "x") for i in range(4)]
    assert _xfact_support(rows) == {"mr": [1, 3]}
