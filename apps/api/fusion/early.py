"""Runtime fusion combiner aggregating branch signals, evidence, and stale-image flags."""

from __future__ import annotations

from dataclasses import dataclass

from apps.api.branches.base import BranchResult
from apps.api.evidence.reverse_image import StaleImageResult
from apps.api.fusion.calibrate import score_to_band
from apps.api.llm.mm_verifier import MMVerifierOutput, detect_classifier_disagreement
from apps.api.schemas.verify import EvidenceItem, VerdictBand


@dataclass(frozen=True)
class CombinedVerdict:
    """Aggregated verdict score, band, evidence gate flag, and explanation flag codes."""

    score: int
    band: VerdictBand
    insufficient_evidence: bool
    retrieval_score: float
    retrieval_summary: str
    reason_flags: list[str]
    reason_details: dict[str, str]


def combine_branch_results(
    *,
    text_res: BranchResult,
    image_res: BranchResult,
    consistency_res: BranchResult,
    metadata_res: BranchResult,
    evidence: list[EvidenceItem],
    stale_result: StaleImageResult,
    mm_output: MMVerifierOutput | None = None,
    live_news_count: int = 0,
) -> CombinedVerdict:
    """Combine parallel branch outputs and validated evidence into a rule-based verdict."""
    supports_cnt = sum(1 for ev in evidence if ev.stance == "supports")
    contradicts_cnt = sum(1 for ev in evidence if ev.stance == "contradicts")
    related_cnt = sum(1 for ev in evidence if ev.stance == "related")
    allowlisted_source = bool(metadata_res.features.get("allowlisted_source"))

    mm_cleared = bool(
        mm_output is not None
        and mm_output.supported == "insufficient"
        and mm_output.confidence >= 0.8
        and contradicts_cnt > 0
        and len(evidence) > 0
    )
    effective_contradicts = 0 if mm_cleared else contradicts_cnt
    disputed = supports_cnt > 0 and effective_contradicts > 0
    refuted = effective_contradicts > 0 and not disputed

    mm_ai_or_morph = bool(
        mm_output is not None and mm_output.image_assessment in {"ai_generated", "manipulated"}
    )
    mm_mismatch = bool(mm_output is not None and mm_output.image_assessment == "mismatch")
    mm_supported = bool(
        mm_output is not None
        and mm_output.supported == "supported"
        and mm_output.confidence >= 0.7
        and (len(mm_output.cited_doc_ids) > 0 or allowlisted_source)
        and effective_contradicts == 0
        and not mm_ai_or_morph
        and not mm_mismatch
        and not stale_result.stale_image_flag
    )
    news_corroborated = bool(
        (live_news_count >= 2 or (allowlisted_source and live_news_count >= 1))
        and mm_output is not None
        and mm_output.supported != "contradicted"
        and len(mm_output.cited_doc_ids) > 0
        and effective_contradicts == 0
        and not mm_ai_or_morph
        and not mm_mismatch
        and not stale_result.stale_image_flag
    )
    mm_contradicted = bool(
        mm_output is not None
        and mm_output.supported == "contradicted"
        and mm_output.confidence >= 0.7
        and len(mm_output.cited_doc_ids) > 0
    )

    if refuted:
        retrieval_score = max(0.08, 0.25 - 0.05 * effective_contradicts)
        retrieval_weight = 0.35
        retrieval_summary = f"Contradicted by {effective_contradicts} allowlisted source(s)"
    elif mm_contradicted:
        retrieval_score = 0.18
        retrieval_weight = 0.35
        retrieval_summary = "Refuted by retrieved sources and AI verification"
    elif supports_cnt > 0 and not disputed:
        retrieval_score = min(0.95, 0.78 + 0.06 * supports_cnt)
        retrieval_weight = 0.35
        retrieval_summary = f"Supported by {supports_cnt} allowlisted source(s)"
    elif mm_supported and mm_output is not None and not disputed:
        retrieval_score = min(0.92, 0.74 + 0.14 * float(mm_output.confidence))
        retrieval_weight = 0.35
        retrieval_summary = "Corroborated by retrieved sources and AI verification"
    elif news_corroborated and not disputed:
        retrieval_score = min(0.85, 0.68 + 0.04 * live_news_count)
        retrieval_weight = 0.35
        retrieval_summary = f"Corroborated by {live_news_count} allowlisted news source(s)"
    else:  # "related" alone says nothing about the claim: scored like no evidence
        retrieval_score = 0.50
        retrieval_weight = 0.10
        retrieval_summary = (
            "Fact-checker ratings disagree"
            if disputed
            else (
                f"Related context in {related_cnt} source(s), not judged"
                if related_cnt > 0 and not mm_cleared
                else "No matching allowlisted evidence found"
            )
        )

    unjudged = supports_cnt + contradicts_cnt == 0
    metadata_weight = 0.25 if (allowlisted_source and unjudged) else 0.10
    weighted_sum = 0.0
    total_w = 0.0
    components: list[tuple[float, float, str]] = [
        # Writing style is experimental (macro-F1 0.58, chance 0.50): shown, never scored.
        (text_res.score, 0.0, text_res.status),
        (image_res.score, 0.15, image_res.status),
        (consistency_res.score, 0.15, consistency_res.status),
        (metadata_res.score, metadata_weight, metadata_res.status),
        (retrieval_score, retrieval_weight, "ok"),
    ]
    for val, weight, status in components:
        if status == "ok":
            weighted_sum += val * weight
            total_w += weight

    p_credible = (weighted_sum / total_w) if total_w > 0 else 0.5

    if mm_output is not None:
        if mm_supported or (
            mm_output.supported == "supported"
            and mm_output.confidence >= 0.7
            and effective_contradicts == 0
            and not mm_ai_or_morph
            and not mm_mismatch
        ):
            p_credible = max(p_credible, 0.5 * p_credible + 0.5 * mm_output.confidence)
        elif mm_output.supported == "contradicted" and mm_output.confidence >= 0.7:
            p_credible = min(p_credible, 0.35)

    if mm_ai_or_morph:
        p_credible = min(p_credible, 0.32)
    elif mm_mismatch:
        p_credible = min(p_credible, 0.38)

    if stale_result.stale_image_flag:
        p_credible = min(p_credible, 0.28)
    if refuted:
        p_credible = min(p_credible, 0.30)

    insufficient = (
        (unjudged or disputed or mm_cleared)
        and not mm_supported
        and not news_corroborated
        and not mm_contradicted
        and not stale_result.stale_image_flag
        and not mm_ai_or_morph
    )

    flags: list[str] = []
    details: dict[str, str] = {}

    if stale_result.stale_image_flag:
        flags.append("STALE_IMAGE")
        if stale_result.earliest_seen_date and stale_result.days_older is not None:
            details["STALE_IMAGE"] = (
                f"Earliest appearance dated {stale_result.earliest_seen_date} "
                f"({stale_result.days_older} days before claimed date)."
            )
    if effective_contradicts > 0 or mm_contradicted:
        flags.append("CONTRADICTING_SOURCES")
    elif supports_cnt > 0 or mm_supported or news_corroborated:
        if allowlisted_source and not stale_result.stale_image_flag and not mm_ai_or_morph:
            flags.append("ALLOWLISTED_PUBLISHER")
        flags.append("SUPPORTING_SOURCES")
    elif unjudged or mm_cleared:
        if allowlisted_source and not stale_result.stale_image_flag and not mm_ai_or_morph:
            flags.append("ALLOWLISTED_PUBLISHER")
        related_only = related_cnt > 0 and not mm_cleared
        flags.append("RELATED_FACTCHECKS" if related_only else "NO_SUPPORTING_SOURCES")

    if (consistency_res.status == "ok" and consistency_res.features.get("low_clip_sim")) or (
        mm_mismatch
    ):
        flags.append("LOW_CLIP_SIM")
        if mm_output is not None and mm_output.image_finding:
            details["LOW_CLIP_SIM"] = mm_output.image_finding[:500]
    if (image_res.status == "ok" and image_res.features.get("manipulation_flag")) or mm_ai_or_morph:
        flags.append("IMAGE_MANIPULATION")
        if mm_output is not None and mm_output.image_finding:
            details["IMAGE_MANIPULATION"] = mm_output.image_finding[:500]

    prelim_score, _ = score_to_band(p_credible, insufficient_evidence=insufficient)
    if mm_output is not None:
        if mm_output.rationale.strip():
            flags.append("MM_LLM_VERIFIED")
            details["MM_LLM_VERIFIED"] = mm_output.rationale[:500]
        if detect_classifier_disagreement(prelim_score, mm_output):
            flags.append("MM_LLM_DISAGREEMENT")
            insufficient = True

    final_score, final_band = score_to_band(p_credible, insufficient_evidence=insufficient)
    return CombinedVerdict(
        score=final_score,
        band=final_band,
        insufficient_evidence=insufficient,
        retrieval_score=round(retrieval_score, 4),
        retrieval_summary=retrieval_summary,
        reason_flags=flags,
        reason_details=details,
    )
