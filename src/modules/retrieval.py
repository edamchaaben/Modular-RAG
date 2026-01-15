"""Lightweight retrieval store using pure NumPy for similarity search"""

import os
import pickle
from typing import List, Dict, Optional

import numpy as np


class VectorStore:
    """In-memory vector store backed by NumPy."""

    def __init__(self, embedding_dimension: int, index_type: str = "flat", persist_dir: Optional[str] = None):
        self.embedding_dimension = embedding_dimension
        self.index_type = index_type
        self.persist_dir = persist_dir

        # Stored data
        self.embeddings: np.ndarray = np.empty((0, embedding_dimension), dtype=np.float32)
        self.chunks: List[str] = []
        self.metadata: List[Dict] = []
        self.chunk_ids: List[str] = []

    def add_documents(self, chunks: List[str], embeddings: np.ndarray, metadata: List[Dict], chunk_ids: List[str]):
        if not (len(chunks) == len(embeddings) == len(metadata) == len(chunk_ids)):
            raise ValueError("All inputs must have the same length")

        embeddings = np.asarray(embeddings, dtype=np.float32)
        if embeddings.ndim == 1:
            embeddings = embeddings.reshape(1, -1)

        if embeddings.shape[1] != self.embedding_dimension:
            raise ValueError("Embedding dimension mismatch")

        # Append to store
        self.embeddings = np.vstack([self.embeddings, embeddings]) if self.embeddings.size else embeddings
        self.chunks.extend(chunks)
        self.metadata.extend(metadata)
        self.chunk_ids.extend(chunk_ids)

    def search(self, query_embedding: np.ndarray, top_k: int = 5, similarity_threshold: Optional[float] = None) -> List[Dict]:
        if self.embeddings.size == 0:
            return []

        query = np.asarray(query_embedding, dtype=np.float32)
        if query.ndim > 1:
            query = query.reshape(-1)

        # Cosine similarity
        dot_products = np.dot(self.embeddings, query)
        query_norm = np.linalg.norm(query)
        doc_norms = np.linalg.norm(self.embeddings, axis=1)
        denom = doc_norms * query_norm
        denom[denom == 0] = 1.0
        similarities = dot_products / denom

        # Sort by similarity
        top_indices = np.argsort(similarities)[::-1]

        results = []
        for idx in top_indices[: top_k]:
            score = float(similarities[idx])
            if similarity_threshold is not None and score < similarity_threshold:
                continue

            results.append(
                {
                    "chunk": self.chunks[idx],
                    "metadata": self.metadata[idx],
                    "chunk_id": self.chunk_ids[idx],
                    "score": score,
                }
            )

        # If threshold filtered everything, return the best matches anyway
        if not results:
            for idx in top_indices[: top_k]:
                results.append(
                    {
                        "chunk": self.chunks[idx],
                        "metadata": self.metadata[idx],
                        "chunk_id": self.chunk_ids[idx],
                        "score": float(similarities[idx]),
                    }
                )

        return results

    def delete_document(self, doc_id: str) -> int:
        keep_indices = [i for i, meta in enumerate(self.metadata) if meta.get("doc_id") != doc_id]
        original_total = len(self.metadata)

        if len(keep_indices) == original_total:
            return 0

        self.embeddings = (
            self.embeddings[keep_indices]
            if keep_indices
            else np.empty((0, self.embedding_dimension), dtype=np.float32)
        )
        self.chunks = [self.chunks[i] for i in keep_indices]
        self.metadata = [self.metadata[i] for i in keep_indices]
        self.chunk_ids = [self.chunk_ids[i] for i in keep_indices]

        return original_total - len(keep_indices)

    def save(self, persist_dir: str):
        os.makedirs(persist_dir, exist_ok=True)
        path = os.path.join(persist_dir, "vector_store.pkl")
        with open(path, "wb") as f:
            pickle.dump(
                {
                    "embeddings": self.embeddings,
                    "chunks": self.chunks,
                    "metadata": self.metadata,
                    "chunk_ids": self.chunk_ids,
                    "embedding_dimension": self.embedding_dimension,
                },
                f,
            )

    def load(self, persist_dir: str):
        path = os.path.join(persist_dir, "vector_store.pkl")
        if not os.path.exists(path):
            return

        with open(path, "rb") as f:
            data = pickle.load(f)
            self.embeddings = data.get("embeddings", np.empty((0, self.embedding_dimension), dtype=np.float32))
            self.chunks = data.get("chunks", [])
            self.metadata = data.get("metadata", [])
            self.chunk_ids = data.get("chunk_ids", [])

    def get_stats(self) -> Dict:
        return {
            "num_chunks": len(self.chunks),
            "embedding_dimension": self.embedding_dimension,
            "index_type": self.index_type,
        }