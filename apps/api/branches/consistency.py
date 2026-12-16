"""Image-text mCLIP consistency branch implementing the Branch protocol."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Protocol

from apps.api.branches.base import BranchResult

logger = logging.getLogger(__name__)


class PairScorer(Protocol):
    """Scores how well a caption matches an image (see ml.consistency.clip_score.MClipScorer)."""

    def score_pair(self, text: str, image_bytes: bytes) -> dict[str, float]:
        """Return "cosine_similarity" in [-1, 1] and "consistency_score" in [0, 1]."""
        ...


class ConsistencyBranch:
    """Evaluates semantic alignment between caption text and attached image."""

    def __init__(
        self,
        scorer: PairScorer | None = None,
        min_similarity: float = 0.125,
        model_name: str = "unavailable",
        languages: tuple[str, ...] | None = None,
    ) -> None:
        self._scorer = scorer
        self.languages = languages  # None: every language; else only these were measured
        self.min_similarity = min_similarity  # below this cosine, caption and image differ
        self.model_name = model_name if scorer is not None else "unavailable"

    def predict(self, inputs: dict[str, Any]) -> BranchResult:
        """Compute image-text consistency with mCLIP; unavailable when no model is loaded."""
        text = str(inputs.get("text", "")).strip()
        raw_bytes = inputs.get("image_bytes")
        if not isinstance(raw_bytes, bytes | bytearray) or len(raw_bytes) == 0:
            return BranchResult(score=0.0, status="skipped", summary="Requires image")

        lang = str(inputs.get("lang", ""))
        if self._scorer is not None and self.languages is not None and lang not in self.languages:
            return BranchResult(
                score=0.0,
                status="unavailable",
                summary=f"Image-text check not measured for this language ({lang})",
            )
        if self._scorer is not None:
            scored = self._scorer.score_pair(text, bytes(raw_bytes))
            sim = float(scored["cosine_similarity"])
            low = sim < self.min_similarity
            summary = "Low caption-image semantic match" if low else "Caption matches the image"
            return BranchResult(
                score=round(float(scored["consistency_score"]), 4),
                status="ok",
                summary=summary,
                features={"cosine_similarity": sim, "low_clip_sim": low},
            )

        # No model loaded: say so instead of inventing a score (fusion skips it).
        return BranchResult(score=0.0, status="unavailable", summary="Image-text model not loaded")


def load_consistency_branch(
    models_config: dict[str, Any], thresholds_config: dict[str, Any]
) -> ConsistencyBranch:
    """Load mCLIP from the local folders in config/models.yaml; unavailable if missing."""
    cfg = models_config.get("consistency", {})
    th = thresholds_config.get("consistency", {})
    min_similarity = float(th.get("min_similarity", 0.125))
    languages = tuple(th["languages"]) if th.get("languages") else None
    text_model, image_model = str(cfg.get("text_model", "")), str(cfg.get("image_model", ""))
    if not (
        text_model and image_model and Path(text_model).is_dir() and Path(image_model).is_dir()
    ):
        return ConsistencyBranch(min_similarity=min_similarity)
    try:
        from ml.consistency.clip_score import MClipScorer, SentenceTransformerMClipBackend

        scorer = MClipScorer(SentenceTransformerMClipBackend(text_model, image_model))
    except Exception as exc:  # start without the branch rather than not at all
        logger.warning("image-text model not loaded: %s", exc)
        return ConsistencyBranch(min_similarity=min_similarity)
    return ConsistencyBranch(scorer, min_similarity, Path(text_model).name, languages)
