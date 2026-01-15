"""Lightweight embedding generator without heavy ML dependencies"""

import hashlib
from typing import List, Union, Optional

import numpy as np


class EmbeddingModel:
    """Generate deterministic embeddings using a simple hashing scheme."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str = "cpu",
        batch_size: int = 32,
        embedding_dim: int = 64,
    ):
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.embedding_dim = embedding_dim
        self._embedding_cache: dict[str, np.ndarray] = {}

    def _encode_text(self, text: str) -> np.ndarray:
        """Turn text into a normalized vector using token hashing."""
        vector = np.zeros(self.embedding_dim, dtype=np.float32)

        if not text:
            return vector

        for token in text.split():
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            idx = digest[0] % self.embedding_dim
            vector[idx] += 1.0

        norm = np.linalg.norm(vector)
        if norm > 0:
            vector /= norm
        return vector

    def _embed_single(self, text: str, use_cache: bool) -> np.ndarray:
        if use_cache and text in self._embedding_cache:
            return self._embedding_cache[text]

        embedding = self._encode_text(text)
        if use_cache:
            self._embedding_cache[text] = embedding
        return embedding

    def embed(self, texts: Union[str, List[str]], use_cache: bool = True) -> np.ndarray:
        """Embed a single string or a list of strings."""
        if isinstance(texts, str):
            return self._embed_single(texts, use_cache)

        return np.vstack([self._embed_single(text, use_cache) for text in texts])

    def embed_batch(self, texts: List[str], batch_size: Optional[int] = None) -> np.ndarray:
        """Alias for embed; kept for backward compatibility."""
        _ = batch_size  # Present for API compatibility
        return self.embed(texts, use_cache=True)

    def get_embedding_dimension(self) -> int:
        """Return the embedding dimension."""
        return self.embedding_dim

    def clear_cache(self):
        """Clear embedding cache."""
        self._embedding_cache.clear()

    def cache_size(self) -> int:
        return len(self._embedding_cache)

    def compare_similarity(self, emb1: np.ndarray, emb2: np.ndarray, metric: str = "cosine") -> float:
        """Compute similarity between two vectors using simple metrics."""
        if metric == "cosine":
            denom = float(np.linalg.norm(emb1) * np.linalg.norm(emb2))
            if denom == 0:
                return 0.0
            return float(np.dot(emb1, emb2) / denom)
        if metric == "euclidean":
            return float(1 / (1 + np.linalg.norm(emb1 - emb2)))
        if metric == "dot":
            return float(np.dot(emb1, emb2))
        if metric == "manhattan":
            return float(1 / (1 + np.sum(np.abs(emb1 - emb2))))
        raise ValueError("Unknown metric: use cosine, euclidean, dot, or manhattan")

    def batch_similarities(
        self,
        query_embedding: np.ndarray,
        candidate_embeddings: np.ndarray,
        metric: str = "cosine",
    ) -> np.ndarray:
        """Vectorized similarity scoring."""
        if candidate_embeddings.size == 0:
            return np.array([])

        if metric == "cosine":
            norms = np.linalg.norm(candidate_embeddings, axis=1) * np.linalg.norm(query_embedding)
            norms[norms == 0] = 1.0
            return np.dot(candidate_embeddings, query_embedding) / norms

        if metric == "euclidean":
            distances = np.linalg.norm(candidate_embeddings - query_embedding, axis=1)
            return 1 / (1 + distances)

        if metric == "dot":
            return np.dot(candidate_embeddings, query_embedding)

        return np.array([self.compare_similarity(query_embedding, cand, metric) for cand in candidate_embeddings])