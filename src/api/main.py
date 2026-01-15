"""Full RAG API - All Features Enabled (Eager Loading)"""

import os
import sys
import shutil
import threading
import time
from pathlib import Path
from typing import List, Optional, Dict
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Add src to path
src_path = Path(__file__).parent.parent
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

# Core imports
from modules.config import config
from utils.helpers import validate_file, sanitize_filename
from api.models import UploadResponse, DocumentListResponse, HealthResponse, DocumentInfo
from pydantic import BaseModel

class QueryRequest(BaseModel):
    query: str
    top_k: int = 5
    mode: str = "hybrid"  # vector, graph, hybrid
    enable_thinking: bool = True
    enable_history: bool = True
    enable_review: bool = True
    enable_elimination: bool = True
    session_id: str = "default"

class QueryResponse(BaseModel):
    answer: str
    query: str
    num_sources: int
    sources: List[dict]
    thinking: Optional[str] = None
    reviewed: Optional[bool] = None

# FastAPI app
app = FastAPI(
    title="Full RAG API",
    description="Complete RAG system with all advanced features pre-loaded",
    version="3.2.0 (Full)"
)

app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

# Component registry - All required now
components = {
    # Core
    'document_loader': {'instance': None, 'status': 'pending'},
    'text_chunker': {'instance': None, 'status': 'pending'},
    'embedding_model': {'instance': None, 'status': 'pending'},
    'vector_store': {'instance': None, 'status': 'pending'},
    'answer_generator': {'instance': None, 'status': 'pending'},
    
    # Advanced - Eager loaded
    'graph_rag': {'instance': None, 'status': 'pending'},
    'hybrid_retriever': {'instance': None, 'status': 'pending'},
    'thinking_module': {'instance': None, 'status': 'pending'},
    'history_module': {'instance': None, 'status': 'pending'},
    'review_module': {'instance': None, 'status': 'pending'},
    'elimination_module': {'instance': None, 'status': 'pending'},
    'evaluator': {'instance': None, 'status': 'pending'},
}

initialization_complete = False
init_lock = threading.Lock()

def safe_init(name: str, init_func, required=True):
    """Safely initialize component"""
    try:
        logger.info(f"Loading {name}...")
        start = time.time()
        instance = init_func()
        components[name]['instance'] = instance
        components[name]['status'] = 'active'
        logger.info(f"✓ {name} ({time.time()-start:.1f}s)")
        return instance
    except Exception as e:
        logger.error(f"✗ {name}: {str(e)[:100]}")
        components[name]['status'] = 'error'
        components[name]['error'] = str(e)
        if required:
            logger.error(f"CRITICAL: Required component {name} failed")
            # We don't raise here to allow partial startup, but log specific error
        return None

def initialize_full():
    """Initialize ALL components eagerly"""
    global initialization_complete
    
    logger.info("="*60)
    logger.info("FULL MODE: Loading ALL Components (30-60s expected)")
    logger.info("="*60)
    
    start_time = time.time()

    try:
        # 1. Document Processing
        from modules.ingestion import DocumentLoader
        safe_init('document_loader', lambda: DocumentLoader())
        
        from modules.chunking import TextChunker
        safe_init('text_chunker', lambda: TextChunker(
            chunk_size=config.chunking.chunk_size,
            chunk_overlap=config.chunking.chunk_overlap,
            strategy="fixed"
        ))
        
        # 2. Embedding & Vector Store (Heavy)
        from modules.embeddings import EmbeddingModel
        emb = safe_init('embedding_model', lambda: EmbeddingModel(
            model_name=config.embedding.model_name,
            device=config.embedding.device,
            batch_size=config.embedding.batch_size
        ))
        
        from modules.retrieval import VectorStore
        def init_vs():
            vs = VectorStore(
                embedding_dimension=emb.get_embedding_dimension(),
                index_type="flat",
                persist_dir=config.storage.vector_store_dir
            )
            vs_path = Path(config.storage.vector_store_dir) / "index.faiss"
            if vs_path.exists():
                vs.load(config.storage.vector_store_dir)
            return vs
        if emb:
            safe_init('vector_store', init_vs)
        
        # 3. LLM (Heavy)
        from modules.generation import AnswerGenerator
        llm = safe_init('answer_generator', lambda: AnswerGenerator(
            model_name=config.generation.model_name,
            max_length=config.generation.max_length,
            temperature=config.generation.temperature,
            use_openai=config.generation.use_openai,
            openai_api_key=config.generation.openai_api_key
        ))

        # 4. Intelligence Modules (Depend on LLM)
        if llm:
            from modules.thinking_module import ThinkingModule
            safe_init('thinking_module', lambda: ThinkingModule(llm=llm))
            
            from modules.review_module import ReviewModule
            safe_init('review_module', lambda: ReviewModule(llm=llm))
            
            from modules.evaluation import RAGEvaluator
            safe_init('evaluator', lambda: RAGEvaluator(judge_llm=llm))

        # 5. History & Elimination (Light)
        from modules.history_module import HistoryModule
        safe_init('history_module', lambda: HistoryModule(persist_dir=config.storage.history_dir))
        
        from modules.elimination_module import EliminationModule
        safe_init('elimination_module', lambda: EliminationModule())
        
        # 6. Graph RAG (Can be slow)
        from modules.graph_rag import GraphRAG
        graph = safe_init('graph_rag', lambda: GraphRAG(persist_dir=config.storage.graph_dir))
        
        if graph and components['vector_store']['instance']:
            from modules.hybrid_retriever import HybridRetriever
            safe_init('hybrid_retriever', lambda: HybridRetriever(
                vector_store=components['vector_store']['instance'],
                graph_rag=graph,
                mode="hybrid"
            ))
            
    except Exception as e:
        logger.error(f"Initialization crash: {e}")
    finally:
        with init_lock:
            initialization_complete = True
        
        elapsed = time.time() - start_time
        active_count = sum(1 for c in components.values() if c['status'] == 'active')
        logger.info("="*60)
        logger.info(f"✓ FULL INITIALIZATION COMPLETE in {elapsed:.1f}s")
        logger.info(f"  {active_count}/{len(components)} components active")
        logger.info("="*60)

@app.on_event("startup")
async def startup():
    logger.info("Starting Full RAG API...")
    threading.Thread(target=initialize_full, daemon=True).start()

@app.get("/")
async def root():
    return {"message": "Full RAG API", "version": "3.2.0"}

@app.get("/debug/state")
async def debug_state():
    if not initialization_complete:
        active = sum(1 for c in components.values() if c['status'] == 'active')
        return {
            "status": "initializing",
            "message": f"Startup in progress... {active}/{len(components)} ready. Please wait.",
            "components": {k: v['status'] for k, v in components.items()},
        }
    
    core_active = all(components[c]['status'] == 'active' for c in ['vector_store', 'answer_generator'])
    status = "online" if core_active else "degraded"
    
    comp_status = {k: f"✅ Active" if v['status'] == 'active' else f"❌ {v.get('error','')}" for k, v in components.items()}
    
    # Collect real-time stats with error handling
    stats = {
        "vector_store": {
            "num_chunks": 0
        },
        "graph_rag": {
            "num_entities": 0,
            "num_edges": 0
        }
    }
    
    try:
        if components['document_loader']['status'] == 'active':
            dl = components['document_loader']['instance']
            # Correct attribute is loaded_documents dict
            if hasattr(dl, 'loaded_documents'):
                print(f"DEBUG: DocumentLoader has {len(dl.loaded_documents)} docs")
    
        if components['vector_store']['status'] == 'active':
            vs = components['vector_store']['instance']
            # Check for chunks list (NumPy implementation) or ntotal (FAISS)
            if hasattr(vs, 'chunks'):
                stats['vector_store']['num_chunks'] = len(vs.chunks)
                print(f"DEBUG: VectorStore (NumPy) has {len(vs.chunks)} chunks")
            elif hasattr(vs, 'index'):
                 stats['vector_store']['num_chunks'] = vs.index.ntotal
                 print(f"DEBUG: VectorStore (FAISS) has {vs.index.ntotal} chunks")
            
        if components['graph_rag']['status'] == 'active':
             g_stats = components['graph_rag']['instance'].get_stats()
             stats['graph_rag']['num_entities'] = g_stats.get('num_entities', 0)
             stats['graph_rag']['num_edges'] = g_stats.get('num_edges', 0)
             print(f"DEBUG: Graph has {stats['graph_rag']['num_entities']} entities and {stats['graph_rag']['num_edges']} edges")
    except Exception as e:
        logger.error(f"Error collecting stats: {e}")
        print(f"DEBUG ERROR: {e}")
        # Return the error in the response so frontend can show it
        return {
            "status": status,
            "components": comp_status,
            "mode": "FULL (Eager Loading)",
            "stats": stats,
            "timestamp": time.time(),
            "debug_error": str(e), # <--- Expose error here
            "config": {
                "embedding_model": config.embedding.model_name,
                "generation_model": config.generation.model_name,
                "chunk_size": config.chunking.chunk_size,
                "storage_dir": config.storage.base_dir
            }
        }

    return {
        "status": status,
        "components": comp_status,
        "mode": "FULL (Eager Loading)",
        "stats": stats,
        "timestamp": time.time(),
        "debug_error": None,
        "config": {
            "embedding_model": config.embedding.model_name,
            "generation_model": config.generation.model_name,
            "chunk_size": config.chunking.chunk_size,
            "storage_dir": config.storage.base_dir
        }
    }

def get_component(name: str):
    if not initialization_complete:
        raise HTTPException(503, "System initializing (Full Mode - wait 30-60s)")
    if components[name]['status'] != 'active':
        raise HTTPException(503, f"Component {name} failed to load")
    return components[name]['instance']

@app.post('/upload', response_model=UploadResponse)
async def upload(file: UploadFile = File(...)):
    try:
        filename = sanitize_filename(file.filename)
        file_path = os.path.join(config.storage.documents_dir, filename)
        
        with open(file_path, 'wb') as f:
            shutil.copyfileobj(file.file, f)
        
        doc = get_component('document_loader').load(file_path)
        chunks = get_component('text_chunker').chunk(doc.content, metadata={'doc_id': doc.doc_id})
        
        chunk_texts = [c.text for c in chunks]
        embeddings = get_component('embedding_model').embed_batch(chunk_texts)
        
        get_component('vector_store').add_documents(
            chunks=chunk_texts,
            embeddings=embeddings,
            metadata=[c.metadata for c in chunks],
            chunk_ids=[c.chunk_id for c in chunks]
        )
        get_component('vector_store').save(config.storage.vector_store_dir)
        
        # Graph update
        if components['graph_rag']['instance']:
            components['graph_rag']['instance'].add_document_to_graph(
                doc_id=doc.doc_id, chunks=chunks, embeddings=embeddings, metadata=doc.metadata
            )
            components['graph_rag']['instance'].save()
            
        return UploadResponse(success=True, message=f"Uploaded {filename}", doc_id=doc.doc_id, filename=filename, num_chunks=len(chunks))
    except Exception as e:
        logger.error(f"Upload error: {e}")
        raise HTTPException(500, str(e))

@app.post('/query', response_model=QueryResponse)
async def query(req: QueryRequest):
    try:
        # 1. History
        history_context = ""
        if req.enable_history:
            try:
                history_context = get_component('history_module').get_context(req.session_id)
            except: pass
        
        # 2. Thinking
        thoughts = None
        if req.enable_thinking:
            try:
                thoughts = get_component('thinking_module').reflect(req.query, [])
            except: pass
            
        # 3. Retrieval
        query_emb = get_component('embedding_model').embed(req.query)
        retriever = get_component('hybrid_retriever') if req.mode == 'hybrid' else get_component('vector_store')
        
        if req.mode == 'hybrid':
             results = retriever.retrieve(query_emb, top_k=req.top_k*2)
        else:
             results = retriever.search(query_emb, top_k=req.top_k*2)
             
        # 4. Elimination
        if req.enable_elimination and results:
             try:
                results = get_component('elimination_module').eliminate(req.query, results, top_k=req.top_k)
             except: pass
             
        if not results:
            return QueryResponse(answer="No info found", query=req.query, num_sources=0, sources=[])
            
        # 5. Generate
        response = get_component('answer_generator').generate(
            query=req.query,
            context_chunks=results,
            history_context=history_context
        )
        answer = response['answer']
        
        # 6. Review
        reviewed = None
        if req.enable_review:
            try:
                 rev = get_component('review_module').review(req.query, answer, results)
                 if not rev.get('approved', True):
                     answer = rev.get('revised_answer', answer)
                     reviewed = True
            except: pass
            
        # 7. Update History
        if req.enable_history:
             try:
                get_component('history_module').add_interaction(req.query, answer, results)
             except: pass
             
        return QueryResponse(answer=answer, query=req.query, num_sources=len(results), sources=results, thinking=str(thoughts), reviewed=reviewed)
    except Exception as e:
        logger.error(f"Query error: {e}")
        raise HTTPException(500, str(e))

@app.get('/health', response_model=HealthResponse)
def health():
    return HealthResponse(status='ok')

@app.get('/documents', response_model=DocumentListResponse)
async def list_docs():
    docs = get_component('document_loader').list_documents()
    return DocumentListResponse(documents=[DocumentInfo(**d) for d in docs], total=len(docs))

class EvaluationRequest(BaseModel):
    query: str
    reference_answer: Optional[str] = None

@app.post('/evaluation/run')
async def run_evaluation(req_body: EvaluationRequest):
    """Run evaluation on a query with optional ground truth"""
    try:
        evaluator = get_component('evaluator')
        if not evaluator:
            logger.warning("Evaluator component not available")
            return {
                "error": "Evaluator not initialized",
                "metrics": {"overall_score": 0}
            }
        
        req = QueryRequest(query=req_body.query)
        res = await query(req)
        # Extract ground truth from request, correctly handling Optional
        ground_truth = req_body.reference_answer if req_body.reference_answer else None
        
        logger.info(f"Running evaluation for query: {req_body.query[:50]}...")
        metrics = evaluator.evaluate_answer(req_body.query, res.answer, ground_truth=ground_truth, sources=res.sources)
        
        # Ensure judge metrics are properly populated with debug logging
        if 'judge' in metrics:
            if 'error' in metrics['judge']:
                logger.warning(f"Judge evaluation error: {metrics['judge']['error']}")
            else:
                logger.info(f"Judge metrics computed: relevance={metrics['judge'].get('relevance')}")
        else:
            logger.warning("No judge metrics in evaluation result")
        
        logger.info(f"Evaluation complete. Overall score: {metrics.get('overall_score', 0):.2f}")
        
        return {
            "metrics": metrics,
            "answer": res.answer,
            "sources": res.sources
        }
    except Exception as e:
        logger.error(f"Evaluation error: {e}", exc_info=True)
        return {
            "error": str(e),
            "metrics": {"overall_score": 0},
            "answer": "Error during evaluation"
        }

@app.get('/graph/stats')
async def graph_stats():
    """Get graph statistics for debugging"""
    try:
        graph_rag = components.get('graph_rag', {}).get('instance')
        if not graph_rag:
            return {"error": "Graph RAG not initialized", "status": components.get('graph_rag', {}).get('status')}
        
        stats = graph_rag.get_stats()
        return {
            "graph_initialized": True,
            "stats": stats,
            "has_spacy": graph_rag.nlp is not None,
            "graph_nodes": len(graph_rag.graph.nodes()),
            "graph_edges": len(graph_rag.graph.edges())
        }
    except Exception as e:
        logger.error(f"Graph stats error: {e}")
        return {"error": str(e)}

@app.get('/graph/visualize')
async def visualize_graph():
    """Generate graph visualization for frontend"""
    try:
        graph_rag = components.get('graph_rag', {}).get('instance')
        if not graph_rag:
            raise HTTPException(503, "Graph RAG not available")
        
        # Generate graph data
        graph = graph_rag.graph
        
        # Check if graph has any nodes
        if len(graph.nodes()) == 0:
            logger.warning("Graph is empty - no entities extracted yet")
            # Return empty but valid response
            return {
                'nodes': [],
                'edges': [],
                'stats': {
                    'total_nodes': 0,
                    'total_edges': 0,
                    'displayed_nodes': 0,
                    'displayed_edges': 0,
                    'message': 'No entities extracted. Graph will populate as documents are uploaded.'
                }
            }
        
        nodes = []
        edges = []
        
        for node in graph.nodes():
            node_data = graph.nodes[node]
            nodes.append({
                'id': str(node),
                'label': str(node_data.get('text', node))[:30],
                'type': node_data.get('type', 'entity'),
                'entity_type': node_data.get('label', 'UNKNOWN')
            })
        
        for edge in graph.edges():
            edge_data = graph.edges[edge]
            edges.append({
                'from': str(edge[0]),
                'to': str(edge[1]),
                'label': edge_data.get('relation', '')
            })
        
        return {
            'nodes': nodes[:100],  # Limit to 100 nodes for performance
            'edges': edges[:200],   # Limit to 200 edges
            'stats': {
                'total_nodes': len(graph.nodes()),
                'total_edges': len(graph.edges()),
                'displayed_nodes': min(len(nodes), 100),
                'displayed_edges': min(len(edges), 200)
            }
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Graph visualization error: {e}")
        raise HTTPException(500, str(e))


