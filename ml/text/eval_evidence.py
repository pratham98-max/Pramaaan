"""Measure the evidence search (``python -m ml.text.eval_evidence --retrieval``) and the
stance model (``--stance``)."""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import openpyxl

from apps.api.core.lang import normalize_text
from apps.api.evidence.claim_extract import extract_claims
from apps.api.evidence.stance import NLIStanceClassifier, StanceClassifier
from retrieval.build_corpus import CorpusDoc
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


STANCE_MODEL = "models/pretrained/mDeBERTa-v3-base-mnli-xnli"
# Premise after the title: the two candidates, and the retriever's snippet (first 400 of the text).
PASSAGES: dict[str, Callable[[CorpusDoc, str], str]] = {
    "investigation_head600": lambda _doc, body: body[:600],
    "investigation_tail600": lambda _doc, body: body[-600:],
    "text400": lambda doc, _body: doc.text[:400],
}
MIN_CONTRADICTS = 0.70
MAX_SUPPORTS = 0.05


def _investigations(directory: Path) -> dict[str, str]:
    """Whole investigation per fact-check URL (the index keeps only its first 1000 characters)."""
    bodies: dict[str, str] = {}
    for path in sorted(directory.glob("*.xlsx")):
        book = openpyxl.load_workbook(path, read_only=True, data_only=True)
        rows = book.active.iter_rows(values_only=True)
        header = [str(cell) for cell in next(rows, ())]
        column = "article_link" if "article_link" in header else "link"
        for values in rows:
            row = {k: str(v).strip() for k, v in zip(header, values, strict=False) if v is not None}
            if row.get("title") or row.get("investigation"):
                bodies.setdefault(row.get(column, ""), row.get("investigation", ""))
        book.close()
    return bodies


def _runtime_claim(text: str) -> str:
    """The claim the API classifies for a post."""
    text = normalize_text(text)
    return (extract_claims(text) or [text[:200]])[0]


def _shares(stances: list[str]) -> dict[str, float]:
    names = ("contradicts", "supports", "related")
    return {name: round(stances.count(name) / len(stances), 4) for name in names}


def evaluate_pairs(clf: StanceClassifier, pairs: list[dict[str, str]]) -> dict[str, Any]:
    """Accuracy on the hand-written pairs, per kind and language, with every miss listed."""
    rows = [
        {**p, "predicted": clf.classify(_runtime_claim(p["claim"]), p["evidence"])} for p in pairs
    ]

    def accuracy(key: str) -> dict[str, Any]:
        groups: defaultdict[str, list[bool]] = defaultdict(list)
        for row in rows:
            groups[row[key]].append(row["predicted"] == row["expected"])
        return {
            name: {"support": len(hits), "correct": sum(hits)}
            for name, hits in sorted(groups.items())
        }

    return {
        "support": len(rows),
        "accuracy": round(sum(r["predicted"] == r["expected"] for r in rows) / len(rows), 4),
        "per_kind": accuracy("kind"),
        "per_language": accuracy("lang"),
        "denial_judged_supports": sum(
            r["kind"] == "denial" and r["predicted"] == "supports" for r in rows
        ),
        "other_event_judged_contradicts": sum(
            r["kind"] == "other_event" and r["predicted"] == "contradicts" for r in rows
        ),
        "misses": [r for r in rows if r["predicted"] != r["expected"]],
    }


def evaluate_own_articles(
    clf: StanceClassifier,
    docs: list[CorpusDoc],
    queries: list[RetrievalQuery],
    bodies: dict[str, str],
    sample: int = 300,
) -> dict[str, Any]:
    """How each claim's own fact-check is judged, per premise."""
    picked = random.Random(SEED).sample(queries, min(sample, len(queries)))
    by_id = {doc.doc_id: doc for doc in docs}
    premises: dict[str, Any] = {}
    for name, cut in PASSAGES.items():
        stances: list[str] = []
        by_lang: defaultdict[str, list[str]] = defaultdict(list)
        for q in picked:
            doc = by_id[next(iter(q.relevant_doc_ids))]
            premise = f"{doc.title} {cut(doc, bodies[doc.url])}".strip()
            stance = clf.classify(_runtime_claim(q.claim), premise)
            stances.append(stance)
            by_lang[q.lang].append(stance)
        premises[name] = {
            **_shares(stances),
            "per_language": {
                lang: {"support": len(s), **_shares(s)} for lang, s in sorted(by_lang.items())
            },
        }
    return {"support": len(picked), "premises": premises}


def stance_verdict(pairs: dict[str, Any], articles: dict[str, Any]) -> dict[str, Any]:
    """Apply the pass rule to the premise with the most "contradicts"."""
    premises = articles["premises"]
    best = max(premises, key=lambda name: premises[name]["contradicts"])
    shares = premises[best]
    checks = {
        "no_denial_judged_supports": pairs["denial_judged_supports"] == 0,
        "no_other_event_judged_contradicts": pairs["other_event_judged_contradicts"] == 0,
        "own_article_contradicts_at_least_70pct": shares["contradicts"] >= MIN_CONTRADICTS,
        "own_article_supports_at_most_5pct": shares["supports"] <= MAX_SUPPORTS,
    }
    return {"best_premise": best, "checks": checks, "passed": all(checks.values())}


def measure_stance(pairs_path: Path, data: Path) -> dict[str, Any]:
    """Run the NLI model on the pairs and on FactDrill claim/own-article pairs."""
    clf = NLIStanceClassifier(STANCE_MODEL)
    lines = pairs_path.read_text(encoding="utf-8").splitlines()
    pairs = evaluate_pairs(clf, [json.loads(line) for line in lines if line.strip()])
    docs, queries = load_factdrill(data)
    articles = evaluate_own_articles(clf, docs, queries, _investigations(data))
    verdict = stance_verdict(pairs, articles)
    return {
        "model": Path(STANCE_MODEL).name,
        "seed": SEED,
        "used_by_api": False,
        "decision": (
            f"Gate {'passed' if verdict['passed'] else 'failed'}. The API does not use this "
            "model; matched fact-checks are shown as related and not judged."
        ),
        "verdict": verdict,
        "pairs": pairs,
        "factdrill_own_article": articles,
    }


def main() -> None:
    """Write docs/results/retrieval_factdrill.json or docs/results/stance_eval.json."""
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--retrieval", action="store_true")
    task.add_argument("--stance", action="store_true")
    parser.add_argument("--pairs", type=Path, default=Path("data/samples/stance_pairs.jsonl"))
    parser.add_argument("--index-dir", type=Path, default=Path("retrieval/index"))
    parser.add_argument("--data", type=Path, default=Path("data/raw/factdrill"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    name = "stance_eval" if args.stance else "retrieval_factdrill"
    args.out = args.out or Path(f"docs/results/{name}.json")

    if args.stance:
        result = measure_stance(args.pairs, args.data)
    else:
        meta = json.loads((args.index_dir / "index_meta.json").read_text(encoding="utf-8"))
        embedder = SentenceTransformerEmbedder(meta["embedder"])
        _, queries = load_factdrill(args.data)
        result = compare_queries(VectorIndex.load(args.index_dir), embedder, queries)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2))  # ASCII, safe on any console


if __name__ == "__main__":
    main()
