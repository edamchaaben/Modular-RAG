"""Graph RAG implementation using NetworkX for knowledge graph-based retrieval"""

import networkx as nx
import numpy as np
from typing import List, Dict, Set, Tuple, Optional
from collections import defaultdict
import pickle
from pathlib import Path


class GraphRAG:
    """Graph-based RAG using knowledge graphs"""
    
    def __init__(self, use_neo4j: bool = False, persist_dir: Optional[str] = None):
        """
        Initialize Graph RAG
        
        Args:
            use_neo4j: Whether to use Neo4j (not implemented yet, uses NetworkX)
            persist_dir: Directory to save/load graph
        """
        self.graph = nx.DiGraph()
        self.use_neo4j = use_neo4j
        self.persist_dir = persist_dir
        
        # Entity extraction (lazy load)
        self.nlp = None
        
        # Statistics
        self.stats = {
            'num_documents': 0,
            'num_chunks': 0,
            'num_entities': 0,
            'num_edges': 0
        }
    
    def _load_nlp(self):
        """Lazy load spaCy model"""
        if self.nlp is None:
            try:
                import spacy
                # Try to load small English model
                try:
                    self.nlp = spacy.load("en_core_web_sm")
                except OSError:
                    print("Downloading spaCy model...")
                    import subprocess
                    subprocess.run(["python", "-m", "spacy", "download", "en_core_web_sm"])
                    self.nlp = spacy.load("en_core_web_sm")
                print("SpaCy model loaded successfully")
            except ImportError:
                print("Warning: spaCy not installed. Entity extraction disabled.")
                self.nlp = None
    
    def add_document_to_graph(
        self,
        doc_id: str,
        chunks: List,
        embeddings: np.ndarray,
        metadata: Optional[Dict] = None
    ):
        """
        Add document with chunks and entities to graph
        
        Args:
            doc_id: Document ID
            chunks: List of Chunk objects
            embeddings: Numpy array of chunk embeddings
            metadata: Document metadata
       """
        # Add document node
        self.graph.add_node(
            doc_id,
            type='document',
            **(metadata or {})
        )
        self.stats['num_documents'] += 1
        
        # Add chunks
        for idx, chunk in enumerate(chunks):
            chunk_id = chunk.chunk_id
            
            # Add chunk node
            self.graph.add_node(
                chunk_id,
                type='chunk',
                text=chunk.text,
                embedding=embeddings[idx] if embeddings is not None else None,
                metadata=chunk.metadata
            )
            
            # Link document to chunk
            self.graph.add_edge(doc_id, chunk_id, relation='CONTAINS')
            self.stats['num_chunks'] += 1
            self.stats['num_edges'] += 1
            
            # Extract and add entities
            if self.nlp is None:
                self._load_nlp()
            
            if self.nlp:
                entities = self._extract_entities(chunk.text)
                for entity in entities:
                    entity_id = f"entity_{entity['text'].lower().replace(' ', '_')}"
                    
                    # Add entity node if doesn't exist
                    if not self.graph.has_node(entity_id):
                        self.graph.add_node(
                            entity_id,
                            type='entity',
                            label=entity['label'],
                            text=entity['text']
                        )
                        self.stats['num_entities'] += 1
                    
                    # Link chunk to entity
                    self.graph.add_edge(chunk_id, entity_id, relation='MENTIONS')
                    self.stats['num_edges'] += 1
        
        # Add similarity edges between chunks
        if embeddings is not None:
            self._add_similarity_edges([c.chunk_id for c in chunks], embeddings)
    
    def _extract_entities(self, text: str) -> List[Dict]:
        """
        Extract named entities using spaCy
        
        Args:
            text: Text to extract entities from
            
        Returns:
            List of entity dicts
        """
        if not self.nlp:
            return []
        
        doc = self.nlp(text[:100000])  # Limit text length for processing
        entities = []
        
        for ent in doc.ents:
            # Filter to important entity types
            if ent.label_ in ['PERSON', 'ORG', 'GPE', 'PRODUCT', 'EVENT', 'LAW', 'WORK_OF_ART']:
                entities.append({
                    'text': ent.text,
                    'label': ent.label_,
                    'start': ent.start_char,
                    'end': ent.end_char
                })
        
        return entities
    
    def _add_similarity_edges(
        self,
        chunk_ids: List[str],
        embeddings: np.ndarray,
        threshold: float = 0.7
    ):
        """
        Add similarity edges between semantically similar chunks
        
        Args:
            chunk_ids: List of chunk IDs
            embeddings: Chunk embeddings
            threshold: Similarity threshold
        """
        from sklearn.metrics.pairwise import cosine_similarity
        
        # Compute similarity matrix
        sim_matrix = cosine_similarity(embeddings)
        
        # Add edges for similar chunks
        for i in range(len(chunk_ids)):
            for j in range(i + 1, len(chunk_ids)):
                if sim_matrix[i][j] > threshold:
                    self.graph.add_edge(
                        chunk_ids[i],
                        chunk_ids[j],
                        relation='SIMILAR_TO',
                        score=float(sim_matrix[i][j])
                    )
                    self.stats['num_edges'] += 1
    
    def graph_based_retrieval(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        expand_neighbors: int = 2,
        alpha: float = 0.6
    ) -> List[str]:
        """
        Retrieve using graph traversal + vector similarity
        
        Args:
            query_embedding: Query embedding
            top_k: Number of results to return
            expand_neighbors: Number of neighbors to expand per candidate
            alpha: Weight for vector score vs graph score (0-1)
            
        Returns:
            List of chunk IDs ranked by relevance
        """
        # Step 1: Find initial candidates using vector similarity
        chunk_nodes = [n for n, d in self.graph.nodes(data=True) if d.get('type') == 'chunk']
        
        if not chunk_nodes:
            return []
        
        # Get embeddings and compute similarities
        candidates = []
        for node_id in chunk_nodes:
            node_data = self.graph.nodes[node_id]
            if 'embedding' in node_data and node_data['embedding'] is not None:
                embedding = node_data['embedding']
                similarity = np.dot(query_embedding, embedding) / (
                    np.linalg.norm(query_embedding) * np.linalg.norm(embedding)
                )
                candidates.append((node_id, similarity))
        
        if not candidates:
            return []
        
        # Sort by similarity and take top candidates
        candidates.sort(key=lambda x: x[1], reverse=True)
        initial_candidates = [c[0] for c in candidates[:top_k * 2]]
        
        # Step 2: Expand using graph traversal
        expanded_chunks = set(initial_candidates)
        for chunk_id in initial_candidates:
            # Get neighbors
            neighbors = list(self.graph.neighbors(chunk_id))
            
            # Filter to chunk nodes and add top neighbors
            chunk_neighbors = [
                n for n in neighbors 
                if self.graph.nodes[n].get('type') == 'chunk'
            ][:expand_neighbors]
            
            expanded_chunks.update(chunk_neighbors)
        
        # Step 3: Re-rank using PageRank on subgraph
        if len(expanded_chunks) > 1:
            subgraph = self.graph.subgraph(expanded_chunks)
            try:
                pagerank_scores = nx.pagerank(subgraph)
            except:
                # If PageRank fails, use degree centrality
                pagerank_scores = {n: 1.0 / len(expanded_chunks) for n in expanded_chunks}
        else:
            pagerank_scores = {list(expanded_chunks)[0]: 1.0}
        
        # Step 4: Combine vector similarity + graph importance
        final_scores = {}
        candidate_dict = dict(candidates)
        
        for chunk_id in expanded_chunks:
            vector_score = candidate_dict.get(chunk_id, 0.0)
            graph_score = pagerank_scores.get(chunk_id, 0.0)
            
            # Weighted combination
            final_scores[chunk_id] = alpha * vector_score + (1 - alpha) * graph_score
        
        # Step 5: Return top-k
        ranked = sorted(final_scores.items(), key=lambda x: x[1], reverse=True)
        return [chunk_id for chunk_id, score in ranked[:top_k]]
    
    def get_chunk_context(self, chunk_id: str, max_neighbors: int = 3) -> List[Dict]:
        """
        Get context for a chunk by retrieving its neighbors
        
        Args:
            chunk_id: Chunk ID
            max_neighbors: Maximum neighbors to retrieve
            
        Returns:
            List of neighbor chunks with metadata
        """
        if not self.graph.has_node(chunk_id):
            return []
        
        neighbors = list(self.graph.neighbors(chunk_id))
        context = []
        
        for neighbor_id in neighbors[:max_neighbors]:
            node_data = self.graph.nodes[neighbor_id]
            if node_data.get('type') == 'chunk':
                context.append({
                    'chunk_id': neighbor_id,
                    'text': node_data.get('text', ''),
                    'metadata': node_data.get('metadata', {})
                })
        
        return context
    
    def get_entity_chunks(self, entity_text: str) -> List[str]:
        """
        Get all chunks that mention a specific entity
        
        Args:
            entity_text: Entity text to search for
            
        Returns:
            List of chunk IDs
        """
        entity_id = f"entity_{entity_text.lower().replace(' ', '_')}"
        
        if not self.graph.has_node(entity_id):
            return []
        
        # Get predecessors (chunks that mention this entity)
        mentioning_chunks = list(self.graph.predecessors(entity_id))
        return [c for c in mentioning_chunks if self.graph.nodes[c].get('type') == 'chunk']
    
    def visualize_graph(self, output_path: str = 'graph.html', max_nodes: int = 100):
        """
        Visualize graph using pyvis
        
        Args:
            output_path: Output HTML file path
            max_nodes: Maximum number of nodes to visualize
        """
        try:
            from pyvis.network import Network
            
            # Create network
            net = Network(height='750px', width='100%', directed=True, notebook=False)
            
            # Sample nodes if too many
            nodes = list(self.graph.nodes())
            if len(nodes) > max_nodes:
                nodes = nodes[:max_nodes]
            
            subgraph = self.graph.subgraph(nodes)
            
            # Add nodes with colors based on type
            color_map = {
                'document': '#FF6B6B',
                'chunk': '#4ECDC4',
                'entity': '#95E1D3'
            }
            
            for node_id in subgraph.nodes():
                node_data = subgraph.nodes[node_id]
                node_type = node_data.get('type', 'unknown')
                color = color_map.get(node_type, '#CCCCCC')
                
                label = node_id[:50]  # Truncate long IDs
                if node_type == 'entity':
                    label = node_data.get('text', node_id)
                
                net.add_node(node_id, label=label, color=color, title=node_type)
            
            # Add edges
            for edge in subgraph.edges(data=True):
                source, target, data = edge
                relation = data.get('relation', '')
                net.add_edge(source, target, title=relation)
            
            # Save
            net.show(output_path)
            print(f"Graph visualization saved to {output_path}")
            
        except ImportError:
            print("pyvis not installed. Install with: pip install pyvis")
    
    def save(self, path: Optional[str] = None):
        """Save graph to disk with enhanced error handling"""
        try:
            # Determine save path
            if path:
                save_path = path
            elif self.persist_dir:
                save_path = str(Path(self.persist_dir) / 'graph.pkl')
            else:
                save_path = 'graph.pkl'
            
            save_path_obj = Path(save_path)
            
            # Create parent directory
            save_path_obj.parent.mkdir(parents=True, exist_ok=True)
            print(f"📁 Directory created/verified: {save_path_obj.parent}")
            
            # Update stats before saving
            self.stats['num_edges'] = self.graph.number_of_edges()
            
            # Prepare data
            data_to_save = {
                'graph': self.graph,
                'stats': self.stats
            }
            
            # Save
            with open(save_path_obj, 'wb') as f:
                pickle.dump(data_to_save, f)
            
            # Verify
            if save_path_obj.exists():
                file_size = save_path_obj.stat().st_size
                print(f"✅ Graph saved successfully to {save_path_obj}")
                print(f"   File size: {file_size} bytes")
                print(f"   Stats: {self.stats}")
            else:
                print(f"⚠️ WARNING: Save completed but file not found at {save_path_obj}")
                
        except Exception as e:
            print(f"❌ ERROR saving graph: {e}")
            import traceback
            traceback.print_exc()
            raise e
    
    def load(self, path: Optional[str] = None):
        """Load graph from disk with enhanced error handling"""
        try:
            # Determine load path
            if path:
                load_path = path
            elif self.persist_dir:
                load_path = str(Path(self.persist_dir) / 'graph.pkl')
            else:
                load_path = 'graph.pkl'
            
            load_path_obj = Path(load_path)
            
            if not load_path_obj.exists():
                raise FileNotFoundError(f"Graph file not found: {load_path_obj}")
            
            print(f"📂 Loading graph from {load_path_obj}")
            
            with open(load_path_obj, 'rb') as f:
                data = pickle.load(f)
            
            self.graph = data['graph']
            self.stats = data['stats']
            
            print(f"✅ Graph loaded successfully")
            print(f"   Stats: {self.stats}")
            
        except Exception as e:
            print(f"❌ ERROR loading graph: {e}")
            import traceback
            traceback.print_exc()
            raise e
    
    def get_stats(self) -> Dict:
        """Get graph statistics with live count"""
        self.stats['num_edges'] = self.graph.number_of_edges()
        self.stats['num_entities'] = len([n for n, d in self.graph.nodes(data=True) if d.get('type') == 'entity'])
        self.stats['num_documents'] = len([n for n, d in self.graph.nodes(data=True) if d.get('type') == 'document'])
        return self.stats
