"""The writing-style model is shown as experimental and never moves the verdict."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from apps.api.branches import text as text_module
from apps.api.branches.base import BranchResult
from apps.api.branches.text import TextBranch
from apps.api.evidence.reverse_image import StaleImageResult
from apps.api.fusion.early import CombinedVerdict, combine_branch_results
from apps.api.schemas.verify import EvidenceItem

SUPPORT = EvidenceItem(
    title="The Hindu confirms satellite launch",
    url="https://www.thehindu.com/sci-tech/test",
    publisher="The Hindu",
    date="2026-12-01",
    stance="supports",
    similarity=0.8,
)


def _fuse(text_score: float, evidence: list[EvidenceItem]) -> CombinedVerdict:
    skipped = BranchResult(score=0.0, status="skipped", summary="No image")
    return combine_branch_results(
        text_res=BranchResult(text_score, "ok", "x"),
        image_res=skipped,
        consistency_res=skipped,
        metadata_res=BranchResult(0.55, "ok", "x"),
        evidence=evidence,
        stale_result=StaleImageResult(False, None, None, None, None),
    )


@pytest.mark.parametrize("evidence", [[], [SUPPORT]], ids=["no-evidence", "supported"])
def test_text_score_changes_nothing(evidence: list[EvidenceItem]) -> None:
    low, high = _fuse(0.0, evidence), _fuse(1.0, evidence)
    assert (low.score, low.band, low.reason_flags) == (high.score, high.band, high.reason_flags)
    assert not {"TEXT_RISK", "TEXT_CREDIBLE"} & set(low.reason_flags + high.reason_flags)


def test_confident_style_alone_stays_uncertain() -> None:
    verdict = _fuse(1.0, [])
    assert verdict.band == "uncertain" and verdict.score <= 59


def test_missing_model_folder_falls_back(tmp_path: Path) -> None:
    branch = TextBranch(model_dir=tmp_path / "none")
    assert branch.temperature == 1.0 and branch.model_name.startswith("tfidf")


@pytest.mark.parametrize("text", ["😂😂😂", "word " * 1000, "Pune madhe aaj flood ala bhai"])
def test_odd_input_gets_a_probability(text: str, tmp_path: Path) -> None:
    assert 0.0 <= TextBranch(model_dir=tmp_path).predict_credible_prob(text) <= 1.0


def test_summary_says_experimental_and_not_scored(tmp_path: Path) -> None:
    summary = TextBranch(model_dir=tmp_path).predict({"text": "Metro timetable"}).summary
    assert summary.startswith("Experimental, not part of the score: writing style")


def test_temperature_divides_logits_and_long_posts_are_cut_at_128(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    seen: dict[str, object] = {}

    def tokenizer(_text: str, **kwargs: object) -> dict[str, object]:
        seen.update(kwargs)
        return {}

    def model(**_kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(logits=torch.tensor([[2.0, 0.0]]))

    monkeypatch.setattr(
        text_module, "_try_load_hf_text_model", lambda _d: (tokenizer, model, torch)
    )
    (tmp_path / "calibration.json").write_text('{"temperature": 2.0}', encoding="utf-8")

    branch = TextBranch(model_dir=tmp_path)

    assert branch.model_name == tmp_path.name and branch.temperature == 2.0
    assert branch.predict_credible_prob("x") == pytest.approx(0.7311, abs=1e-4)  # sigmoid(2/2)
    assert seen["max_length"] == 128 and seen["truncation"] is True
