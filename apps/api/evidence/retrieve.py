"""Local corpus evidence retrieval over FAISS / VectorIndex."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from apps.api.evidence.stance import content_tokens
from retrieval.build_index import VectorIndex
from retrieval.embed import TextEmbedder


@dataclass(frozen=True)
class EvidenceCandidate:
    """Retrieved evidence document prior to stance scoring and link validation."""

    doc_id: str
    title: str
    url: str
    publisher: str
    date: str
    snippet: str
    similarity: float
    source_type: str = "corpus"
    verdict_hint: str | None = None


class LocalCorpusRetriever:
    """Retrieves top-k evidence candidates from a loaded VectorIndex."""

    def __init__(
        self, index: VectorIndex, embedder: TextEmbedder, min_similarity: float = 0.50
    ) -> None:
        """`min_similarity` is the cut-off for corpus hits; it depends on the embedder."""
        self._index = index
        self._embedder = embedder
        self.min_similarity = min_similarity

    @property
    def version(self) -> str:
        """Embedder name reported in the API's model_versions."""
        name = Path(self._embedder.model_name).name
        return "hashing-char-ngram" if name == "hashing" else name

    def retrieve(self, query: str, top_k: int = 5) -> list[EvidenceCandidate]:
        """Search the local vector index for `query` and return EvidenceCandidates."""
        if not query.strip() or top_k <= 0 or not self._index.docs:
            return []
        q_emb = self._embedder.encode_queries([query])[0]
        is_large_hashing = self.version == "hashing-char-ngram" and len(self._index.docs) > 200
        fetch_k = max(top_k * 6, 30) if is_large_hashing else top_k
        hits = self._index.search(q_emb, top_k=fetch_k)
        q_tokens = content_tokens(query[:400]) if is_large_hashing else set()
        min_shared = (
            min(4, max(2, (len(q_tokens) + 2) // 3)) if len(q_tokens) >= 2 else len(q_tokens)
        )
        candidates: list[EvidenceCandidate] = []
        for doc, sim in hits:
            if is_large_hashing and min_shared > 0:
                doc_tokens = content_tokens(f"{doc.title} {doc.text}")
                if len(q_tokens & doc_tokens) < min_shared:
                    continue
            candidates.append(
                EvidenceCandidate(
                    doc_id=doc.doc_id,
                    title=doc.title,
                    url=doc.url,
                    publisher=doc.source,
                    date=doc.published_at[:10],
                    snippet=doc.text[:400],
                    similarity=round(max(0.0, min(1.0, float(sim))), 4),
                    source_type="corpus",
                    verdict_hint=doc.label,
                )
            )
            if len(candidates) >= top_k:
                break
        return candidates
