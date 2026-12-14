"""FactDrill loading, e5 prefixes and the retriever fallback."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import openpyxl

from apps.api.main import load_retriever
from retrieval.build_corpus import CorpusDoc
from retrieval.build_index import VectorIndex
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
    assert docs[0].title == "I" * 120 and docs[0].text == "I" * 1000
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
