"""Measure the FactDrill evidence search (``python -m ml.text.eval_evidence --retrieval``)."""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from apps.api.core.lang import normalize_text
from apps.api.evidence.claim_extract import extract_claims
from retrieval.build_index import VectorIndex
from retrieval.embed import SentenceTransformerEmbedder, TextEmbedder
from retrieval.eval_retrieval import RetrievalQuery, compute_recall_at_k
from retrieval.factdrill import load_factdrill

SEED = 42
NOTE = (
    "Optimistic: the indexed text (title + first 1000 characters of the investigation) may quote "
    "the claim. Claims are the fact-checker's wording, not real social-media posts. A hit on "
    "another publisher's fact-check of the same claim counts as a miss."
)


def _flat(text: str) -> str:
    return " ".join(text.lower().split())


def evaluate(
    index: VectorIndex,
    embedder: TextEmbedder,
    queries: list[RetrievalQuery],
    sample: int = 2000,
    cutoff: float | None = None,
) -> dict[str, Any]:
    """Recall@1/5 of claim to own article, plus the similarity cut-off and what it lets through.

    Args:
        index: index built from the same documents as `queries`.
        embedder: the embedder that built the index.
        queries: claims with their own document id and language.
        sample: number of claims drawn with seed 42.
        cutoff: similarity cut-off to test; default is the 5th percentile measured here.

    Returns:
        JSON-ready metrics, overall and per language.
    """
    rng = random.Random(SEED)
    picked = rng.sample(queries, min(sample, len(queries)))
    rows = {doc.doc_id: i for i, doc in enumerate(index.docs)}
    own_rows = [rows[next(iter(q.relevant_doc_ids))] for q in picked]
    q_embs = embedder.encode_queries([q.claim for q in picked])

    own = np.einsum("ij,ij->i", q_embs, index.embeddings[own_rows])
    threshold = cutoff if cutoff is not None else round(float(np.percentile(own, 5)), 4)
    retrieved: list[list[str]] = []
    best_other: list[float] = []
    for q, emb in zip(picked, q_embs, strict=True):
        hits = index.search(emb, top_k=6)
        retrieved.append([doc.doc_id for doc, _ in hits])
        best_other.append(max(s for d, s in hits if d.doc_id not in q.relevant_doc_ids))
    # A random other article for each claim (offset 1..n-1 never lands on its own).
    others = [(row + rng.randrange(1, len(rows))) % len(rows) for row in own_rows]
    random_sim = np.einsum("ij,ij->i", q_embs, index.embeddings[others])

    by_lang: defaultdict[str, list[int]] = defaultdict(list)
    for i, q in enumerate(picked):
        by_lang[q.lang].append(i)

    def recall(ids: list[int]) -> dict[str, Any]:
        found = compute_recall_at_k(
            [retrieved[i] for i in ids], [picked[i].relevant_doc_ids for i in ids], ks=(1, 5)
        )
        return {"support": len(ids), **found}

    quoted = {
        i
        for i, (q, row) in enumerate(zip(picked, own_rows, strict=True))
        if _flat(q.claim)[:80] in _flat(index.docs[row].text)
    }
    unquoted = [i for i in range(len(picked)) if i not in quoted]
    return {
        "note": NOTE,
        "embedder": Path(embedder.model_name).name,
        "docs": len(index.docs),
        "seed": SEED,
        "overall": recall(list(range(len(picked)))),
        "per_language": {lang: recall(ids) for lang, ids in sorted(by_lang.items())},
        "claim_start_quoted_in_article": round(len(quoted) / len(picked), 4),
        "overall_claim_not_quoted": recall(unquoted) if unquoted else None,
        "min_similarity": threshold,
        "own_article_clears_min_similarity": round(float((own >= threshold).mean()), 4),
        "own_article_similarity_p5_p50_p95": [
            round(float(x), 4) for x in np.percentile(own, [5, 50, 95])
        ],
        "random_other_article_clears_min_similarity": round(
            float((random_sim >= threshold).mean()), 4
        ),
        "best_other_article_clears_min_similarity": round(
            float((np.asarray(best_other) >= threshold).mean()), 4
        ),
    }


def compare_queries(
    index: VectorIndex, embedder: TextEmbedder, queries: list[RetrievalQuery]
) -> dict[str, Any]:
    """Whole text (what the API sends) against its top extracted sentence, same claims and cut-off.

    Returns:
        The whole-text metrics, with the one-sentence run under ``first_claim_sentence``.
    """
    whole = [replace(q, claim=normalize_text(q.claim)) for q in queries]
    first = [replace(q, claim=(extract_claims(q.claim) or [q.claim[:200]])[0]) for q in whole]
    result = evaluate(index, embedder, whole)
    other = evaluate(index, embedder, first, cutoff=result["min_similarity"])
    for key in ("note", "embedder", "docs", "seed", "claim_start_quoted_in_article"):
        del other[key]
    del other["overall_claim_not_quoted"]
    return {"query": "whole_text", **result, "first_claim_sentence": other}


def main() -> None:
    """Evaluate retrieval/index and write docs/results/retrieval_factdrill.json."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retrieval", action="store_true", required=True)
    parser.add_argument("--index-dir", type=Path, default=Path("retrieval/index"))
    parser.add_argument("--data", type=Path, default=Path("data/raw/factdrill"))
    parser.add_argument("--out", type=Path, default=Path("docs/results/retrieval_factdrill.json"))
    args = parser.parse_args()

    meta = json.loads((args.index_dir / "index_meta.json").read_text(encoding="utf-8"))
    embedder = SentenceTransformerEmbedder(meta["embedder"])
    _, queries = load_factdrill(args.data)
    result = compare_queries(VectorIndex.load(args.index_dir), embedder, queries)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
