"""Elimination module for filtering irrelevant information with deduplication"""

from typing import List, Dict, Optional
import numpy as np
import logging

logger = logging.getLogger(__name__)

class EliminationModule:
    """Filter irrelevant chunks with semantic deduplication and smart scoring"""
    
    def __init__(self, embedding_model=None):
        """
        Initialize elimination module
        
        Args:
            embedding_model: Optional embedding model for semantic deduplication
        """
        self.embedding_model = embedding_model
    
    def eliminate(self, query: str, chunks: List[Dict], top_k: int = 5) -> List[Dict]:
        """Eliminate and filter chunks with semantic deduplication using MMR"""
        if not chunks:
            return []
        
        # Step 1: Score all chunks
        scored_chunks = []
        for chunk in chunks:
            score = self._compute_chunk_score(query, chunk)
            chunk_copy = chunk.copy()
            chunk_copy['elimination_score'] = score
            scored_chunks.append(chunk_copy)
        
        # Step 2: Deduplicate semantically similar chunks
        deduplicated = self._semantic_deduplication(scored_chunks)
        
        # Step 3: Use MMR for diversity instead of simple top-k
        final_chunks = self.limit_by_diversity(deduplicated, max_chunks=top_k)
        
        return final_chunks
    
    def filter_chunks(
        self,
        query: str,
        chunks: List[Dict],
        threshold: float = 0.5,
        method: str = 'hybrid'
    ) -> List[Dict]:
        """
        Eliminate irrelevant chunks with normalized scoring
        
        Args:
            query: User query
            chunks: List of retrieved chunks
            threshold: Relevance threshold
            method: Filtering method ('keyword', 'bm25', 'hybrid')
            
        Returns:
            Filtered list of chunks
        """
        if method == 'keyword':
            scored_chunks = self._keyword_scoring(query, chunks)
        elif method == 'bm25':
            scored_chunks = self._bm25_scoring(query, chunks)
        else:  # hybrid
            keyword_scores = self._keyword_scoring(query, chunks)
            bm25_scores = self._bm25_scoring(query, chunks)
            
            # Normalize and combine scores
            scored_chunks = []
            for i, chunk in enumerate(chunks):
                keyword_norm = keyword_scores[i]['relevance_score']
                bm25_norm = bm25_scores[i]['relevance_score']
                combined_score = (keyword_norm * 0.4 + bm25_norm * 0.6)
                
                chunk_copy = chunk.copy()
                chunk_copy['relevance_score'] = combined_score
                scored_chunks.append(chunk_copy)
        
        # Filter by threshold
        filtered = [c for c in scored_chunks if c['relevance_score'] >= threshold]
        
        # Sort by relevance
        filtered.sort(key=lambda x: x['relevance_score'], reverse=True)
        
        return filtered
    
    def _semantic_deduplication(self, chunks: List[Dict], similarity_threshold: float = 0.85) -> List[Dict]:
        """Remove semantically duplicate chunks"""
        # If we have an embedding model, prefer that
        if self.embedding_model:
            return self._embedding_based_dedup(chunks, similarity_threshold)
        
        # Otherwise fallback to text-based dedup
        return self._text_based_dedup(chunks, similarity_threshold)
    
    def _compute_jaccard_similarity(self, text1: str, text2: str) -> float:
        """Helper for Jaccard similarity"""
        words1 = set(text1.lower().split())
        words2 = set(text2.lower().split())
        
        if not words1 or not words2:
            return 0.0
            
        intersection = len(words1 & words2)
        union = len(words1 | words2)
        
        return intersection / union if union > 0 else 0.0

    def _compute_chunk_score(self, query: str, chunk: Dict) -> float:
        """Compute relevance score for a chunk"""
        # Keyword overlap
        chunk_text = chunk.get('chunk', '')
        keyword_score = self._compute_jaccard_similarity(query, chunk_text)
        
        # Length penalty (prefer balanced length)
        chunk_len = len(chunk_text.split())
        length_penalty = 1.0 if 50 < chunk_len < 500 else 0.7
        
        # Use existing score if available
        base_score = chunk.get('score', 0.5)
        
        return (keyword_score * 0.4 + base_score * 0.4 + length_penalty * 0.2)
    
    def _keyword_scoring(self, query: str, chunks: List[Dict]) -> List[Dict]:
        """Score chunks using keyword overlap"""
        scored = []
        for chunk in chunks:
            chunk_copy = chunk.copy()
            chunk_copy['relevance_score'] = self._compute_jaccard_similarity(query, chunk.get('chunk', ''))
            scored.append(chunk_copy)
        return scored
    
    def _bm25_scoring(self, query: str, chunks: List[Dict]) -> List[Dict]:
        """Score chunks using BM25"""
        try:
            from rank_bm25 import BM25Okapi
            
            # Prepare corpus
            corpus = [chunk.get('chunk', '').split() for chunk in chunks]
            
            # Create BM25 model
            bm25 = BM25Okapi(corpus)
            
            # Score query
            query_tokens = query.split()
            scores = bm25.get_scores(query_tokens)
            
            # Normalize scores to 0-1
            max_score = max(scores) if len(scores) > 0 and max(scores) > 0 else 1
            normalized_scores = scores / max_score
            
            # Attach scores
            scored = []
            for i, chunk in enumerate(chunks):
                chunk_copy = chunk.copy()
                chunk_copy['relevance_score'] = float(normalized_scores[i])
                scored.append(chunk_copy)
            
            return scored
            
        except ImportError:
            print("Warning: rank-bm25 not installed. Falling back to keyword scoring.")
            return self._keyword_scoring(query, chunks)
    
    def remove_duplicates(
        self,
        chunks: List[Dict],
        threshold: float = 0.85,
        method: str = 'text'
    ) -> List[Dict]:
        """Wrapper for public API compatibility"""
        if method == 'embedding' and self.embedding_model:
            return self._embedding_based_dedup(chunks, threshold)
        return self._text_based_dedup(chunks, threshold)
    
    def _text_based_dedup(
        self,
        chunks: List[Dict],
        threshold: float
    ) -> List[Dict]:
        """Remove duplicates using text similarity"""
        if not chunks:
            return []
        
        # Sort by score first so we keep the best version of duplicates
        sorted_chunks = sorted(chunks, key=lambda x: x.get('elimination_score', 0), reverse=True)
        unique_chunks = [sorted_chunks[0]]
        
        for chunk in sorted_chunks[1:]:
            is_duplicate = False
            chunk_text = chunk.get('chunk', '')
            
            for unique_chunk in unique_chunks:
                unique_text = unique_chunk.get('chunk', '')
                similarity = self._compute_jaccard_similarity(chunk_text, unique_text)
                
                if similarity >= threshold:
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                unique_chunks.append(chunk)
        
        return unique_chunks
    
    def _embedding_based_dedup(
        self,
        chunks: List[Dict],
        threshold: float
    ) -> List[Dict]:
        """Remove duplicates using embedding similarity"""
        if not chunks:
            return []
        
        # Get embeddings for all chunks
        texts = [c.get('chunk', '') for c in chunks]
        embeddings = self.embedding_model.embed(texts)
        
        unique_indices = [0]
        
        for i in range(1, len(embeddings)):
            is_duplicate = False
            
            for j in unique_indices:
                # Cosine similarity
                norm_i = np.linalg.norm(embeddings[i])
                norm_j = np.linalg.norm(embeddings[j])
                
                if norm_i > 0 and norm_j > 0:
                   similarity = np.dot(embeddings[i], embeddings[j]) / (norm_i * norm_j)
                else:
                   similarity = 0
                
                if similarity >= threshold:
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                unique_indices.append(i)
        
        return [chunks[i] for i in unique_indices]
    
    def filter_by_metadata(
        self,
        chunks: List[Dict],
        criteria: Dict
    ) -> List[Dict]:
        """Filter chunks by metadata criteria"""
        filtered = []
        
        for chunk in chunks:
            metadata = chunk.get('metadata', {})
            matches = True
            
            for key, value in criteria.items():
                if metadata.get(key) != value:
                    matches = False
                    break
            
            if matches:
                filtered.append(chunk)
        
        return filtered
    
    def limit_by_diversity(
        self,
        chunks: List[Dict],
        max_chunks: int = 5,
        diversity_weight: float = 0.3
    ) -> List[Dict]:
        """Select diverse chunks using MMR (Maximal Marginal Relevance)"""
        if len(chunks) <= max_chunks:
            return chunks
        
        # Ensure chunks have relevance scores
        for c in chunks:
            if 'relevance_score' not in c:
                c['relevance_score'] = c.get('elimination_score', c.get('score', 0.5))
        
        selected = [chunks[0]]
        remaining = chunks[1:]
        
        while len(selected) < max_chunks and remaining:
            best_score = -float('inf')
            best_idx = 0
            
            for i, candidate in enumerate(remaining):
                relevance = candidate['relevance_score']
                
                # Calculate max similarity to already selected chunks
                max_similarity = 0
                candidate_text = candidate.get('chunk', '')
                
                for selected_chunk in selected:
                     selected_text = selected_chunk.get('chunk', '')
                     similarity = self._compute_jaccard_similarity(candidate_text, selected_text)
                     max_similarity = max(max_similarity, similarity)
                
                # MMR score
                mmr_score = (1 - diversity_weight) * relevance - diversity_weight * max_similarity
                
                if mmr_score > best_score:
                    best_score = mmr_score
                    best_idx = i
            
            selected.append(remaining.pop(best_idx))
        
        return selected
