"""Regressions for wrong verdicts: stale image, stance negation, Indic tokens, Marathi."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image

from apps.api.branches.consistency import ConsistencyBranch
from apps.api.core.lang import WORD_RE, detect_language
from apps.api.evidence.reverse_image import evaluate_stale_image
from apps.api.evidence.stance import LexicalStanceClassifier
from scraper.pipeline.lang_filter import detect_lang


def test_old_photo_without_claimed_date_is_not_stale() -> None:
    result = evaluate_stale_image(claimed_date=None, exif_date="2020-01-01", matches=[])
    assert result.stale_image_flag is False
    assert result.earliest_seen_date == "2020-01-01"


@pytest.mark.parametrize(
    ("claim", "evidence"),
    [
        (
            "Government will ban UPI payments from Monday",
            "Government denies it will ban UPI payments from Monday",
        ),
        (
            "Vaccine causes infertility in women",
            "Experts: it is untrue that vaccine causes infertility in women",
        ),
        (
            "Mumbai police arrested actor Sharma yesterday",
            "Mumbai police arrested man with fake currency, actor Sharma praises police",
        ),
    ],
)
def test_news_with_denial_or_refute_words_is_not_a_verdict(claim: str, evidence: str) -> None:
    for source_type, hint in (("rss", "credible"), ("news_api", None)):
        stance = LexicalStanceClassifier().classify(claim, evidence, hint, source_type)
        assert stance == "related"


def test_fact_check_calling_claim_untrue_contradicts() -> None:
    stance = LexicalStanceClassifier().classify(
        "Vaccine causes infertility in women",
        "It is untrue that vaccine causes infertility in women",
        source_type="rss",
    )
    assert stance == "contradicts"


def test_indic_words_stay_whole() -> None:
    assert WORD_RE.findall("पुणे शहरात पूर आला।") == ["पुणे", "शहरात", "पूर", "आला"]
    assert WORD_RE.findall("சென்னையில் மழை") == ["சென்னையில்", "மழை"]
    assert WORD_RE.findall("কলকাতায় বৃষ্টি") == ["কলকাতায়", "বৃষ্টি"]


@pytest.mark.parametrize("detect", [detect_language, detect_lang])
def test_marathi_without_common_marker_words(detect) -> None:  # type: ignore[no-untyped-def]
    assert detect("सोलापूर जिल्ह्यात उद्या शाळांना सुट्टी") == "mr"
    assert detect("आज दिल्ली में मौसम साफ है।") == "hi"


def test_consistency_without_model_reports_unavailable() -> None:
    buf = BytesIO()
    Image.new("RGB", (8, 8)).save(buf, format="PNG")
    result = ConsistencyBranch().predict({"text": "x", "image_bytes": buf.getvalue()})
    assert result.status == "unavailable"


def test_dockerfile_copies_every_package_the_api_imports() -> None:
    dockerfile = Path("docker/api.Dockerfile").read_text(encoding="utf-8")
    for needed in ("COPY apps", "COPY config", "COPY ml", "COPY retrieval", "COPY data/samples"):
        assert needed in dockerfile
    requirements = Path("requirements.txt").read_text(encoding="utf-8")
    for package in ("numpy", "scikit-learn", "psycopg"):
        assert package in requirements
