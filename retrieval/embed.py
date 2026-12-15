"""Multilingual text embedding wrappers for retrieval indexing and search."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray


class TextEmbedder(Protocol):
    """Protocol for dense L2-normalized text embedders."""

    model_name: str

    @property
    def dim(self) -> int:
        """Embedding vector dimensionality."""
        ...

    def encode(self, texts: list[str]) -> NDArray[np.float32]:
        """Encode texts into L2-normalized float32 embeddings [N, dim]."""
        ...

    def encode_queries(self, texts: list[str]) -> NDArray[np.float32]:
        """Encode search queries (e5 treats them differently from documents)."""
        ...


class SentenceTransformerEmbedder:
    """Wrapper around LaBSE or multilingual-e5-base via sentence-transformers."""

    def __init__(
        self, model_name: str = "sentence-transformers/LaBSE", local_files_only: bool = False
    ) -> None:
        from sentence_transformers import SentenceTransformer, models

        self.model_name = model_name
        self._model: Any
        local = Path(model_name)
        pooling_missing = local.is_dir() and not (local / "1_Pooling" / "config.json").exists()
        if pooling_missing and "e5" in model_name.lower():
            # The local e5 copy has no 1_Pooling folder. e5 is mean pooling + L2 norm.
            word = models.Transformer(model_name, max_seq_length=512)
            pool = models.Pooling(word.get_word_embedding_dimension(), pooling_mode="mean")
            self._model = SentenceTransformer(modules=[word, pool, models.Normalize()])
        else:
            self._model = SentenceTransformer(model_name, local_files_only=local_files_only)
        self._dim = int(self._model.get_sentence_embedding_dimension())

    @property
    def dim(self) -> int:
        return self._dim

    def encode(self, texts: list[str]) -> NDArray[np.float32]:
        """Encode documents using sentence-transformers with L2 normalization."""
        return self._encode(texts, "passage: ")

    def encode_queries(self, texts: list[str]) -> NDArray[np.float32]:
        """Encode search queries; e5 expects the ``query: `` prefix."""
        return self._encode(texts, "query: ")

    def _encode(self, texts: list[str], prefix: str) -> NDArray[np.float32]:
        if "e5" in self.model_name.lower():
            texts = [t if t.startswith(("query:", "passage:")) else prefix + t for t in texts]
        embs = self._model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
        return np.asarray(embs, dtype=np.float32)


class HashingDenseEmbedder:
    """Lightweight deterministic char-ngram dense embedder for offline tests and CPU fallback."""

    model_name = "hashing"

    def __init__(self, dim: int = 384) -> None:
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    def encode(self, texts: list[str]) -> NDArray[np.float32]:
        """Project texts into L2-normalized character 3-5 gram vectors."""
        mat = np.zeros((len(texts), self._dim), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            cleaned = " ".join(text.lower().split())
            tokens = cleaned.split()
            features: list[str] = list(tokens)
            for n in (3, 4, 5):
                if len(cleaned) >= n:
                    features.extend(cleaned[i : i + n] for i in range(len(cleaned) - n + 1))
            for feat in features:
                digest = hashlib.blake2b(feat.encode(), digest_size=4).digest()
                bucket = int.from_bytes(digest, "big") % self._dim
                mat[row_idx, bucket] += 1.0
            norm = float(np.linalg.norm(mat[row_idx]))
            if norm > 0.0:
                mat[row_idx] /= norm
        return mat

    def encode_queries(self, texts: list[str]) -> NDArray[np.float32]:
        """Queries and documents are hashed the same way."""
        return self.encode(texts)
