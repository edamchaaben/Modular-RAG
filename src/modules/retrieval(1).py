"""Retrieval module using FAISS vector store"""

import os
import pickle
from typing import List, Dict, Tuple, Optional
import numpy as np
import faiss
from pathlib import Path


class VectorStore:
    """FAISS-based vector store for similarity search"""
    
    def __init__(
        self,
        embedding_dimension: int,
        index_type: str = "flat",
        persist_dir: Optional[str] = None
    ):
        """
        Initialize vector store
        
        Args:
            embedding_dimension: Dimension of embeddings
            index_type: Type of FAISS index (flat, ivf, hnsw)
            persist_dir: Directory to persist the index
        """
        self.embedding_dimension = embedding_dimension
        self.index_type = index_type
        self.persist_dir = persist_dir
        
        # Initialize FAISS index
        if index_type == "flat":
            self.index = faiss.IndexFlatL2(embedding_dimension)
        elif index_type == "ivf":
            # IVF index for faster search on large datasets
            quantizer = faiss.IndexFlatL2(embedding_dimension)
            self.index = faiss.IndexIVFFlat(quantizer, embedding_dimension, 100)
        elif index_type == "hnsw":
            # HNSW index for even faster search
            self.index = faiss.IndexHNSWFlat(embedding_dimension, 32)
        else:
            raise ValueError(f"Unknown index type: {index_type}")
        
        # Storage for chunks and metadata
        self.chunks: List[str] = []
        self.metadata: List[Dict] = []
        self.chunk_ids: List[str] = []
        
        # Load existing index if available
        if persist_dir and os.path.exists(persist_dir):
            self.load(persist_dir)
    
    def add_documents(
        self,
        chunks: List[str],
        embeddings: np.ndarray,
        metadata: List[Dict],
        chunk_ids: List[str]
    ):
        """
        Add documents to the vector store
        
        Args:
            chunks: List of text chunks
            embeddings: Numpy array of embeddings
            metadata: List of metadata dicts
            chunk_ids: List of chunk IDs
        """
        if len(chunks) != len(embeddings) != len(metadata) != len(chunk_ids):
            raise ValueError("All inputs must have the same length")
        
        # Ensure embeddings are float32
        embeddings = embeddings.astype('float32')
        
        # Train index if needed (for IVF)
        if self.index_type == "ivf" and not self.index.is_trained:
            self.index.train(embeddings)
        
        # Add to FAISS index
        self.index.add(embeddings)
        
        # Store chunks and metadata
        self.chunks.extend(chunks)
        self.metadata.extend(metadata)
        self.chunk_ids.extend(chunk_ids)
    
    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        similarity_threshold: Optional[float] = None
    ) -> List[Dict]:
        """
        Search for similar chunks
        
        Args:
            query_embedding: Query embedding vector
            top_k: Number of results to return
            similarity_threshold: Minimum similarity score (optional)
            
        Returns:
            List of dicts with chunk, metadata, score, and chunk_id
        """
        if len(self.chunks) == 0:
            return []
        
        # Ensure query is 2D and float32
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)
        query_embedding = query_embedding.astype('float32')
        
        # Search
        distances, indices = self.index.search(query_embedding, min(top_k, len(self.chunks)))
        
        # Convert distances to similarity scores (inverse of L2 distance)
        # Normalize to 0-1 range
        max_distance = distances[0].max() if distances[0].max() > 0 else 1.0
        similarities = 1 - (distances[0] / max_distance)
        
        # Prepare results
        results = []
        for idx, similarity in zip(indices[0], similarities):
            if idx < len(self.chunks):  # Valid index
                # Apply similarity threshold if specified
                if similarity_threshold is not None and similarity < similarity_threshold:
                    continue
                
                results.append({
                    'chunk': self.chunks[idx],
                    'metadata': self.metadata[idx],
                    'chunk_id': self.chunk_ids[idx],
                    'score': float(similarity)
                })
        
        return results
    
    def delete_document(self, doc_id: str) -> int:
        """
        Delete all chunks belonging to a document
        
        Args:
            doc_id: Document ID
            
        Returns:
            Number of chunks deleted
        """
        # Find indices to keep
        indices_to_keep = []
        chunks_to_keep = []
        metadata_to_keep = []
        chunk_ids_to_keep = []
        
        for i, metadata in enumerate(self.metadata):
            if metadata.get('doc_id') != doc_id:
                indices_to_keep.append(i)
                chunks_to_keep.append(self.chunks[i])
                metadata_to_keep.append(self.metadata[i])
                chunk_ids_to_keep.append(self.chunk_ids[i])
        
        deleted_count = len(self.chunks) - len(chunks_to_keep)
        
        if deleted_count > 0:
            # Rebuild index
            self.chunks = chunks_to_keep
            self.metadata = metadata_to_keep
            self.chunk_ids = chunk_ids_to_keep
            
            # Reset and rebuild FAISS index
            self._rebuild_index()
        
        return deleted_count
    
    def _rebuild_index(self):
        """Rebuild the FAISS index from scratch"""
        # Create new index
        if self.index_type == "flat":
            self.index = faiss.IndexFlatL2(self.embedding_dimension)
        elif self.index_type == "ivf":
            quantizer = faiss.IndexFlatL2(self.embedding_dimension)
            self.index = faiss.IndexIVFFlat(quantizer, self.embedding_dimension, 100)
        elif self.index_type == "hnsw":
            self.index = faiss.IndexHNSWFlat(self.embedding_dimension, 32)
        
        # Note: This requires re-embedding all chunks
        # In practice, you'd want to cache embeddings
        print("Warning: Index rebuilt, embeddings need to be re-added")
    
    def save(self, persist_dir: str):
        """
        Save the vector store to disk
        
        Args:
            persist_dir: Directory to save to
        """
        os.makedirs(persist_dir, exist_ok=True)
        
        # Save FAISS index
        index_path = os.path.join(persist_dir, "index.faiss")
        faiss.write_index(self.index, index_path)
        
        # Save metadata
        metadata_path = os.path.join(persist_dir, "metadata.pkl")
        with open(metadata_path, 'wb') as f:
            pickle.dump({
                'chunks': self.chunks,
                'metadata': self.metadata,
                'chunk_ids': self.chunk_ids,
                'embedding_dimension': self.embedding_dimension,
                'index_type': self.index_type
            }, f)
        
        print(f"Vector store saved to {persist_dir}")
    
    def load(self, persist_dir: str):
        """
        Load the vector store from disk
        
        Args:
            persist_dir: Directory to load from
        """
        # Load FAISS index
        index_path = os.path.join(persist_dir, "index.faiss")
        if os.path.exists(index_path):
            self.index = faiss.read_index(index_path)
        
        # Load metadata
        metadata_path = os.path.join(persist_dir, "metadata.pkl")
        if os.path.exists(metadata_path):
            with open(metadata_path, 'rb') as f:
                data = pickle.load(f)
                self.chunks = data['chunks']
                self.metadata = data['metadata']
                self.chunk_ids = data['chunk_ids']
                self.embedding_dimension = data['embedding_dimension']
                self.index_type = data['index_type']
            
            print(f"Vector store loaded from {persist_dir}")
            print(f"Loaded {len(self.chunks)} chunks")
    
    def get_stats(self) -> Dict:
        """Get statistics about the vector store"""
        return {
            'num_chunks': len(self.chunks),
            'embedding_dimension': self.embedding_dimension,
            'index_type': self.index_type,
            'index_size': self.index.ntotal
        }