"""FactDrill loading, e5 prefixes and the retriever fallback."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import openpyxl
import pytest

from apps.api.main import load_retriever
from apps.api.routers.verify import _gather_evidence
from retrieval.build_corpus import CorpusDoc, load_corpus_jsonl, write_corpus_jsonl
from retrieval.build_index import VectorIndex
from retrieval.build_index import main as build_index_main
from retrieval.embed import HashingDenseEmbedder, SentenceTransformerEmbedder
from retrieval.factdrill import load_factdrill

HEADER = ["website", "link", "publish_date", "title", "claim", "investigation"]


def test_e5_queries_and_documents_get_different_prefixes() -> None:
    seen: list[str] = []
    emb = SentenceTransformerEmbedder.__new__(SentenceTransformerEmbedder)
    emb.model_name = "multilingual-e5-base"
    emb._model = SimpleNamespace(encode=lambda t, **k: seen.extend(t) or np.zeros((len(t), 4)))
    emb.encode(["a"])
    emb.encode_queries(["b"])
    assert seen == ["passage: a", "query: b"]


def _save(path: Path, *rows: list[object]) -> None:
    wb = openpyxl.Workbook()
    for row in rows:
        wb.active.append(row)
    wb.save(path)


def test_factdrill_row_becomes_doc_and_query(tmp_path: Path) -> None:
    row = ["boom_hindi", "https://hindi.boomlive.in/a", "29-01-2019 13:55:00", "T", "C", "I"]
    _save(tmp_path / "a.xlsx", HEADER, row)
    docs, queries = load_factdrill(tmp_path)
    assert docs[0].published_at == "2019-01-29" and docs[0].text == "T I"
    assert queries[0].claim == "C" and queries[0].relevant_doc_ids == {docs[0].doc_id}


def test_factdrill_irregular_rows(tmp_path: Path) -> None:
    # factchecker_modified keeps the article in article_link; `link` is the claimant's post.
    _save(
        tmp_path / "factchecker_modified.xlsx",
        ["website", "article_link", "publish_date", "claim", "investigation", "link"],
        ["fc", "https://f.in/x", "2 DAYS AGO", "C", "I" * 2000, "https://twitter.com/p"],
        [None, None, None, None, None, None],
        ["fc", "https://f.in/x", None, "again", "I", None],
        ["fc", "https://f.in/empty", None, "C", None, None],
    )
    docs, queries = load_factdrill(tmp_path)
    assert [d.url for d in docs] == ["https://f.in/x"] and len(queries) == 1
    # FactDrill's investigation text is searched but never shown as a title.
    assert docs[0].title == "Fact-check by fc" and docs[0].text == "I" * 1000
    assert docs[0].published_at == "unknown"


def test_missing_embedder_model_falls_back_to_empty_index(tmp_path: Path) -> None:
    doc = CorpusDoc("d1", "s", "https://a.in/x", "en", "t", "t", "unknown")
    VectorIndex(np.ones((1, 768), dtype=np.float32), [doc]).save(tmp_path, "models/not-there")
    assert json.loads((tmp_path / "index_meta.json").read_text())["embedder"] == "models/not-there"
    retriever = load_retriever(tmp_path, 0.8)
    assert retriever.retrieve("anything") == []
    assert retriever.min_similarity == 0.50 and retriever.version == "hashing-char-ngram"


def test_hashing_index_still_loads(tmp_path: Path) -> None:
    doc = CorpusDoc("d1", "s", "https://a.in/x", "en", "flood photo", "flood photo", "unknown")
    embs = HashingDenseEmbedder().encode(["flood photo"])
    VectorIndex(embs, [doc]).save(tmp_path, "hashing")
    assert load_retriever(tmp_path, 0.8).retrieve("flood photo")[0].doc_id == "d1"


def test_article_link_header_never_falls_back_to_link(tmp_path: Path) -> None:
    _save(
        tmp_path / "factchecker_modified.xlsx",
        ["article_link", "claim", "investigation", "link"],
        [None, "C", "I", "https://twitter.com/p"],
    )
    assert load_factdrill(tmp_path) == ([], [])


def test_corrupt_index_meta_falls_back_to_empty_index(tmp_path: Path) -> None:
    doc = CorpusDoc("d1", "s", "https://a.in/x", "en", "t", "t", "unknown")
    VectorIndex(np.ones((1, 768), dtype=np.float32), [doc]).save(tmp_path, "models/x")
    (tmp_path / "index_meta.json").write_text("{not json", encoding="utf-8")
    assert load_retriever(tmp_path, 0.8).retrieve("anything") == []


def test_default_build_does_not_overwrite_a_model_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus = tmp_path / "corpus.jsonl"
    write_corpus_jsonl(corpus, [CorpusDoc("d1", "s", "https://a.in/x", "en", "t", "t", "x")])
    VectorIndex(np.ones((1, 768), dtype=np.float32), load_corpus_jsonl(corpus)).save(
        tmp_path, "models/e5"
    )
    before = (tmp_path / "vectors.npz").read_bytes()
    argv = ["build_index", "--corpus", str(corpus), "--out-dir", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit, match="models/e5"):
        build_index_main()
    assert (tmp_path / "vectors.npz").read_bytes() == before
    monkeypatch.setattr(sys, "argv", [*argv, "--model", "hashing"])
    build_index_main()
    assert json.loads((tmp_path / "index_meta.json").read_text())["embedder"] == "hashing"


@pytest.mark.asyncio
async def test_local_retriever_gets_the_full_post_text() -> None:
    seen: list[str] = []
    retriever = SimpleNamespace(retrieve=lambda query, top_k: seen.append(query) or [])
    empty = httpx.MockTransport(lambda _req: httpx.Response(200, json={}))
    state = SimpleNamespace(retriever=retriever, factcheck_transport=empty, news_transport=empty)
    request = SimpleNamespace(app=SimpleNamespace(state=state))
    text = "Flood in Pune today. Schools closed for 3 days, officials announced."
    await _gather_evidence(request=request, claims=["Schools closed"], lang="en", text=text)
    assert seen == [text]
