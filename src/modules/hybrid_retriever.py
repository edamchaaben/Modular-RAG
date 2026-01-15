"""Hybrid retrieval combining vector store and graph RAG with smart fusion"""

from typing import List, Dict, Optional
import numpy as np
import logging

logger = logging.getLogger(__name__)

class HybridRetriever:
    """Hybrid retrieval using vector + graph approaches with intelligent fusion"""
    
    def __init__(
        self,
        vector_store,
        graph_rag=None,
        mode: str = 'hybrid',
        fusion_weight: float = 0.6
    ):
        """
        Initialize hybrid retriever
        
        Args:
            vector_store: VectorStore instance
            graph_rag: GraphRAG instance (optional)
            mode: Retrieval mode ('vector', 'graph', 'hybrid')
            fusion_weight: Weight for vector results in hybrid mode (0-1)
        """
        self.vector_store = vector_store
        self.graph_rag = graph_rag
        self.mode = mode
        self.fusion_weight = fusion_weight
        
        if mode in ['graph', 'hybrid'] and graph_rag is None:
            raise ValueError("GraphRAG required for graph or hybrid mode")
    
    def retrieve(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        similarity_threshold: Optional[float] = None
    ) -> List[Dict]:
        """
        Retrieve chunks using configured mode with smart ranking
        
        Args:
            query_embedding: Query embedding vector
            top_k: Number of results to return
            similarity_threshold: Minimum similarity threshold
            
        Returns:
            List of retrieved chunks with normalized scores
        """
        if self.mode == 'vector':
            return self._vector_retrieval(query_embedding, top_k, similarity_threshold)
        elif self.mode == 'graph':
            return self._graph_retrieval(top_k)
        else:  # hybrid
            return self._hybrid_retrieval(query_embedding, top_k, similarity_threshold)
    
    def _hybrid_retrieval(
        self,
        query_embedding: np.ndarray,
        top_k: int,
        similarity_threshold: Optional[float] = None
    ) -> List[Dict]:
        """Smart hybrid retrieval with conflict resolution and deduplication"""
        # Get results from both sources
        vector_results = self._vector_retrieval(query_embedding, top_k * 2, similarity_threshold)
        graph_results = self._graph_retrieval(top_k * 2)
        
        # Normalize scores to 0-1 range
        vector_results = self._normalize_scores(vector_results)
        graph_results = self._normalize_scores(graph_results)
        
        # Merge with weighted fusion
        merged = self._fuse_results(vector_results, graph_results, self.fusion_weight)
        
        # Remove duplicates (same content)
        deduplicated = self._deduplicate_results(merged)
        
        # Re-rank by combined score
        ranked = sorted(deduplicated, key=lambda x: x.get('score', 0), reverse=True)
        
        return ranked[:top_k]
    
    def _normalize_scores(self, results: List[Dict]) -> List[Dict]:
        """Normalize scores to 0-1 range"""
        if not results:
            return results
        
        scores = [r.get('score', 0) for r in results]
        min_score = min(scores) if scores else 0
        max_score = max(scores) if scores else 1
        score_range = max_score - min_score if max_score > min_score else 1
        
        for result in results:
            old_score = result.get('score', 0)
            normalized = (old_score - min_score) / score_range if score_range > 0 else 0.5
            result['score_normalized'] = min(1.0, max(0.0, normalized))
        
        return results
    
    def _fuse_results(
        self,
        vector_results: List[Dict],
        graph_results: List[Dict],
        weight: float
    ) -> List[Dict]:
        """Fuse vector and graph results with weighted averaging"""
        # Create lookup dictionaries by chunk_id
        vector_dict = {r.get('chunk_id', r.get('chunk', '')): r for r in vector_results}
        graph_dict = {r.get('chunk_id', r.get('chunk', '')): r for r in graph_results}
        
        fused = {}
        
        # Add vector results with weight
        for chunk_id, result in vector_dict.items():
            fused[chunk_id] = result.copy()
            fused[chunk_id]['score'] = result.get('score_normalized', 0) * weight
            fused[chunk_id]['source'] = 'vector'
        
        # Merge graph results
        for chunk_id, result in graph_dict.items():
            if chunk_id in fused:
                # Already in vector results - blend scores
                graph_score = result.get('score_normalized', 0) * (1 - weight)
                fused[chunk_id]['score'] = min(1.0, fused[chunk_id]['score'] + graph_score)
                fused[chunk_id]['source'] = 'both'
            else:
                # New from graph - add with graph weight
                fused[chunk_id] = result.copy()
                fused[chunk_id]['score'] = result.get('score_normalized', 0) * (1 - weight)
                fused[chunk_id]['source'] = 'graph'
        
        return list(fused.values())
    
    def _deduplicate_results(self, results: List[Dict]) -> List[Dict]:
        """Remove duplicate content based on text similarity"""
        if not results:
            return results
        
        seen_chunks = {}
        deduplicated = []
        
        for result in sorted(results, key=lambda x: x.get('score', 0), reverse=True):
            chunk_text = result.get('chunk', '').lower()
            
            # Check if similar chunk already seen
            is_duplicate = False
            for seen_text in seen_chunks:
                # Simple similarity: check if >80% of text overlaps
                if self._text_similarity(chunk_text, seen_text) > 0.8:
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                deduplicated.append(result)
                seen_chunks[chunk_text] = result
        
        return deduplicated
    
    def _text_similarity(self, text1: str, text2: str) -> float:
        """Simple text similarity based on word overlap"""
        words1 = set(text1.split())
        words2 = set(text2.split())
        
        if not words1 or not words2:
            return 0.0
        
        intersection = len(words1 & words2)
        union = len(words1 | words2)
        
        return intersection / union if union > 0 else 0.0
    
    def _vector_retrieval(
        self,
        query_embedding: np.ndarray,
        top_k: int,
        similarity_threshold: Optional[float]
    ) -> List[Dict]:
        """Pure vector retrieval"""
        return self.vector_store.search(
            query_embedding,
            top_k=top_k,
            similarity_threshold=similarity_threshold
        )
    
    def _graph_retrieval(
        self,
        query_embedding: np.ndarray,
        top_k: int
    ) -> List[Dict]:
        """Pure graph-based retrieval"""
        chunk_ids = self.graph_rag.graph_based_retrieval(query_embedding, top_k)
        
        # Convert chunk IDs to full chunk data
        results = []
        for chunk_id in chunk_ids:
            if self.graph_rag.graph.has_node(chunk_id):
                node_data = self.graph_rag.graph.nodes[chunk_id]
                results.append({
                    'chunk_id': chunk_id,
                    'chunk': node_data.get('text', ''),
                    'metadata': node_data.get('metadata', {}),
                    'score': 0.8  # Default score for graph results
                })
        
        return results
    
    def _hybrid_retrieval(
        self,
        query_embedding: np.ndarray,
        top_k: int,
        similarity_threshold: Optional[float]
    ) -> List[Dict]:
        """
        Hybrid retrieval combining vector and graph
        
        Strategy:
        1. Get top-k*2 from vector search
        2. Get top-k from graph search
        3. Merge and re-rank
        """
        # Get vector results
        vector_results = self.vector_store.search(
            query_embedding,
            top_k=top_k * 2,
            similarity_threshold=similarity_threshold
        )
        
        # Get graph results
        graph_chunk_ids = []
        if self.graph_rag:
            try:
                graph_chunk_ids = self.graph_rag.graph_based_retrieval(
                    query_embedding,
                    top_k=top_k
                )
            except Exception as e:
                print(f"Warning: Graph retrieval failed: {e}")
                graph_chunk_ids = []
        
        # Merge results
        merged = {}
        
        # Add vector results
        for result in vector_results:
            chunk_id = result['chunk_id']
            merged[chunk_id] = {
                **result,
                'vector_score': result['score'],
                'graph_score': 0.0
            }
        
        # Add/update with graph results
        for idx, chunk_id in enumerate(graph_chunk_ids):
            # Graph score based on rank (higher rank = higher score)
            graph_score = 1.0 - (idx / len(graph_chunk_ids))
            
            if chunk_id in merged:
                merged[chunk_id]['graph_score'] = graph_score
            else:
                # Get chunk data from graph
                if self.graph_rag.graph.has_node(chunk_id):
                    node_data = self.graph_rag.graph.nodes[chunk_id]
                    merged[chunk_id] = {
                        'chunk_id': chunk_id,
                        'chunk': node_data.get('text', ''),
                        'metadata': node_data.get('metadata', {}),
                        'vector_score': 0.0,
                        'graph_score': graph_score
                    }
        
        # Compute hybrid score (weighted combination)
        alpha = 0.6  # Weight for vector score
        for chunk_id in merged:
            merged[chunk_id]['score'] = (
                alpha * merged[chunk_id]['vector_score'] +
                (1 - alpha) * merged[chunk_id]['graph_score']
            )
        
        # Sort by hybrid score and take top-k
        ranked = sorted(merged.values(), key=lambda x: x['score'], reverse=True)
        
        return ranked[:top_k]
    
    def retrieve_with_context(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        include_neighbors: bool = True,
        max_neighbors: int = 2
    ) -> List[Dict]:
        """
        Retrieve chunks with additional context from neighbors
        
        Args:
            query_embedding: Query embedding
            top_k: Number of main results
            include_neighbors: Whether to include neighbor context
            max_neighbors: Max neighbors per result
            
        Returns:
            Results with context
        """
        # Get main results
        results = self.retrieve(query_embedding, top_k)
        
        # Add neighbor context if graph is available and requested
        if include_neighbors and self.graph_rag:
            for result in results:
                chunk_id = result['chunk_id']
                neighbors = self.graph_rag.get_chunk_context(chunk_id, max_neighbors)
                result['context'] = neighbors
        
        return results
    
    def set_mode(self, mode: str):
        """
        Change retrieval mode
        
        Args:
            mode: New mode ('vector', 'graph', 'hybrid')
        """
        if mode not in ['vector', 'graph', 'hybrid']:
            raise ValueError(f"Invalid mode: {mode}")
        
        if mode in ['graph', 'hybrid'] and self.graph_rag is None:
            raise ValueError("GraphRAG not available for this mode")
        
        self.mode = mode
    
    def get_stats(self) -> Dict:
        """Get retrieval statistics"""
        stats = {
            'mode': self.mode,
            'vector_store_size': self.vector_store.get_stats()['num_chunks']
        }
        
        if self.graph_rag:
            stats['graph_stats'] = self.graph_rag.get_stats()
        
        return stats
