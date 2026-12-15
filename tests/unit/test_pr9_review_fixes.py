"""Regressions for the PR #9 review findings."""

from __future__ import annotations

import os
from pathlib import Path

import httpx
import pytest

from apps.api.evidence.retrieve import EvidenceCandidate
from apps.api.evidence.stance import post_negates
from apps.api.main import create_app
from ml.text.dataset import TextRecord
from ml.text.prepare import balance_and_split
from ml.text.train import TrainConfig, run_baseline_experiment

CHECKED = "Government giving free laptops to all students"


def test_denial_in_an_unrelated_sentence_does_not_block_the_rating() -> None:
    post = "Government giving free laptops to all students. This is not about school uniforms."
    assert post_negates(post, CHECKED) is False


def test_denial_in_the_matching_sentence_still_blocks_the_rating() -> None:
    assert post_negates(
        "Hot water does not cure coronavirus, WHO clarifies", "Hot water cures coronavirus"
    )
    post = "Viral: free laptops for all students. The government is not giving free laptops."
    assert post_negates(post, CHECKED)


class _FiveCorpusHits:
    min_similarity = 0.5

    def retrieve(self, text: str, top_k: int = 5) -> list[EvidenceCandidate]:
        del text, top_k
        return [
            EvidenceCandidate(
                doc_id=f"d{i}",
                title=f"Fact check {i}",
                url=f"https://www.boomlive.in/fact-check/{i}",
                publisher="BOOM Live",
                date="2024-01-01",
                snippet="Old flood photo shared as new",
                similarity=0.99 - i * 0.01,
            )
            for i in range(5)
        ]


@pytest.mark.asyncio
async def test_dead_corpus_links_are_replaced_by_later_matches() -> None:
    def links(request: httpx.Request) -> httpx.Response:
        dead = request.url.path.rsplit("/", 1)[-1] in {"0", "1", "2"}
        return httpx.Response(404 if dead else 200)

    app = create_app()
    async with app.router.lifespan_context(app):
        app.state.db_session_factory = None
        app.state.retriever = _FiveCorpusHits()
        empty = httpx.MockTransport(lambda _req: httpx.Response(200, json={}))
        app.state.factcheck_transport = app.state.news_transport = empty
        app.state.rss_transport = empty
        app.state.link_transport = httpx.MockTransport(links)
        app.state.require_public_dns = False
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            body = (
                await client.post("/v1/verify", data={"text": "Flood photo shared today"})
            ).json()
    assert [ev["url"].rsplit("/", 1)[-1] for ev in body["evidence"]] == ["3", "4"]


def test_texts_equal_after_truncation_are_duplicates() -> None:
    long_a = "x" * 5000 + " tail one"
    long_b = "x" * 5000 + " tail two"
    rows = [TextRecord(long_a, "mr", 1, "s"), TextRecord(long_b, "mr", 0, "s")]
    rows += [TextRecord(f"real {i}", "mr", 0, "s") for i in range(20)]
    rows += [TextRecord(f"fake {i}", "mr", 1, "s") for i in range(20)]
    every = [r for part in balance_and_split(rows).values() for r in part]
    assert all(len(r.text) <= 5000 for r in every)
    assert not any(r.text.startswith("xxxx") for r in every)  # same text, both labels: dropped


def test_an_empty_test_file_is_rejected_not_replaced_by_val() -> None:
    cfg = TrainConfig.from_yaml(Path("ml/text/configs/style_xlmr.yaml"))
    rows = [TextRecord(f"real {i}", "en", 0, "s") for i in range(5)]
    rows += [TextRecord(f"fake {i}", "en", 1, "s") for i in range(5)]
    with pytest.raises(ValueError, match="empty"):
        run_baseline_experiment(cfg, rows, rows, test_records=[])


def test_an_empty_factdrill_folder_keeps_the_existing_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from retrieval import factdrill

    index = tmp_path / "retrieval" / "index"
    index.mkdir(parents=True)
    (index / "corpus.jsonl").write_text("kept\n", encoding="utf-8")
    (tmp_path / "data" / "raw" / "factdrill").mkdir(parents=True)
    # The configured embedder folder exists, so only the empty corpus can stop the build.
    (tmp_path / "models" / "pretrained" / "multilingual-e5-base").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit):
        factdrill.main()
    assert (index / "corpus.jsonl").read_text(encoding="utf-8") == "kept\n"
    assert os.listdir(index) == ["corpus.jsonl"]


def test_an_uncached_model_id_falls_back_without_downloading(tmp_path: Path) -> None:
    import json
    import time

    from apps.api.main import load_retriever
    from retrieval.build_corpus import write_corpus_jsonl

    (tmp_path / "vectors.npz").write_bytes(b"")
    write_corpus_jsonl(tmp_path / "docs.jsonl", [])
    (tmp_path / "index_meta.json").write_text(
        json.dumps({"embedder": "nobody-here/not-a-real-model-xyz"}), encoding="utf-8"
    )
    started = time.perf_counter()
    retriever = load_retriever(tmp_path, 0.85)
    assert retriever.retrieve("anything") == []
    assert time.perf_counter() - started < 20  # no network retries


def test_a_denial_only_in_the_checked_claim_also_blocks_the_rating() -> None:
    # "Vaccines do not cause autism" rated True says nothing true about the opposite post.
    assert post_negates("Vaccines cause autism", "Vaccines do not cause autism")


def test_different_denial_words_are_the_same_polarity() -> None:
    assert not post_negates("Vaccines do not cause autism", "Vaccines never cause autism")
