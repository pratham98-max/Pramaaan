"""The image-text branch uses the configured threshold and says when no model is loaded."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

from PIL import Image

from apps.api.branches.consistency import ConsistencyBranch, load_consistency_branch


class _FixedScorer:
    def __init__(self, sim: float) -> None:
        self.sim = sim

    def score_pair(self, text: str, image_bytes: bytes) -> dict[str, float]:
        del text, image_bytes
        return {"cosine_similarity": self.sim, "consistency_score": 0.5}


def _png() -> bytes:
    buf = BytesIO()
    Image.new("RGB", (8, 8)).save(buf, "PNG")
    return buf.getvalue()


def test_the_flag_follows_the_configured_threshold() -> None:
    low = ConsistencyBranch(_FixedScorer(0.20), min_similarity=0.25, model_name="m")
    high = ConsistencyBranch(_FixedScorer(0.30), min_similarity=0.25, model_name="m")
    assert low.predict({"text": "x", "image_bytes": _png()}).features["low_clip_sim"] is True
    assert high.predict({"text": "x", "image_bytes": _png()}).features["low_clip_sim"] is False


def test_missing_model_folders_leave_the_branch_unavailable(tmp_path: Path) -> None:
    branch = load_consistency_branch(
        {"consistency": {"text_model": str(tmp_path / "a"), "image_model": str(tmp_path / "b")}},
        {"consistency": {"min_similarity": 0.25}},
    )
    assert branch.model_name == "unavailable"
    assert branch.predict({"text": "x", "image_bytes": _png()}).status == "unavailable"


def test_languages_without_a_measured_threshold_are_not_checked() -> None:
    branch = ConsistencyBranch(_FixedScorer(0.0), 0.25, "m", languages=("en", "hi", "mr"))
    tamil = branch.predict({"text": "x", "image_bytes": _png(), "lang": "ta"})
    assert tamil.status == "unavailable" and "not measured" in tamil.summary
    assert branch.predict({"text": "x", "image_bytes": _png(), "lang": "hi"}).status == "ok"
