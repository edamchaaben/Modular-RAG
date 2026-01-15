"""ROBUST FastAPI with Graceful Degradation - Never Times Out"""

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

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

src_path = Path(__file__).parent.parent
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

from modules.config import config
from utils.helpers import validate_file, sanitize_filename
from api.models import UploadResponse, DocumentListResponse, DeleteResponse, HealthResponse, DocumentInfo
from pydantic import BaseModel

class SimpleQueryRequest(BaseModel):
    query: str
    top_k: int = 5

class SimpleQueryResponse(BaseModel):
    answer: str
    query: str
    sources: List[dict]

app = FastAPI(title="Robust RAG API", version="3.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global components
components = {
    'document_loader': {'instance': None, 'status': 'pending', 'error': None},
    'text_chunker': {'instance': None, 'status': 'pending', 'error': None},
    'embedding_model': {'instance': None, 'status': 'pending', 'error': None},
    'vector_store': {'instance': None, 'status': 'pending', 'error': None},
    'answer_generator': {'instance': None, 'status': 'pending', 'error': None},
}

initialization_complete = False

def initialize_component(name: str, init_func):
    """Initialize a single component with error handling"""
    try:
        logger.info(f"Initializing {name}...")
        instance = init_func()
        components[name]['instance'] = instance
        components[name]['status'] = 'active'
        logger.info(f"✓ {name} initialized")
        return instance
    except Exception as e:
        logger.error(f"✗ {name} failed: {e}")
        components[name]['status'] = 'error'
        components[name]['error'] = str(e)
        return None

def initialize_all():
    """Initialize all components with graceful degradation"""
    global initialization_complete
    
    logger.info("="*60)
    logger.info("ROBUST INITIALIZATION - Graceful Degradation")
    logger.info("="*60)
    
    # 1. Document Loader
    def init_loader():
        from modules.ingestion import DocumentLoader
        return DocumentLoader()
    initialize_component('document_loader', init_loader)
    
    # 2. Text Chunker
    def init_chunker():
        from modules.chunking import TextChunker
        return TextChunker(
            chunk_size=config.chunking.chunk_size,
            chunk_overlap=config.chunking.chunk_overlap,
            strategy="fixed"
        )
    initialize_component('text_chunker', init_chunker)
    
    # 3. Embedding Model
    def init_embeddings():
        from modules.embeddings import EmbeddingModel
        return EmbeddingModel(
            model_name=config.embedding.model_name,
            device=config.embedding.device,
            batch_size=config.embedding.batch_size
        )
    embedding_model = initialize_component('embedding_model', init_embeddings)
    
    # 4. Vector Store
    def init_vector():
        from modules.retrieval import VectorStore
        embedding_dim = embedding_model.get_embedding_dimension() if embedding_model else 384
        vs = VectorStore(
            embedding_dimension=embedding_dim,
            index_type="flat",
            persist_dir=config.storage.vector_store_dir
        )
        vector_store_path = Path(config.storage.vector_store_dir)
        if (vector_store_path / "index.faiss").exists():
            vs.load(config.storage.vector_store_dir)
        return vs
    initialize_component('vector_store', init_vector)
    
    # 5. Answer Generator
    def init_generator():
        from modules.generation import AnswerGenerator
        return AnswerGenerator(
            model_name=config.generation.model_name,
            max_length=config.generation.max_length,
            temperature=config.generation.temperature,
            use_openai=config.generation.use_openai,
            openai_api_key=config.generation.openai_api_key
        )
    initialize_component('answer_generator', init_generator)
    
    # Mark as complete even if some failed
    initialization_complete = True
    
    active_count = sum(1 for c in components.values() if c['status'] == 'active')
    total_count = len(components)
    
    logger.info("="*60)
    logger.info(f"✓ INITIALIZATION COMPLETE: {active_count}/{total_count} components active")
    logger.info("="*60)

@app.on_event("startup")
async def startup():
    logger.info("Starting ROBUST RAG API...")
    initialization_thread = threading.Thread(target=initialize_all, daemon=True)
    initialization_thread.start()

@app.get("/")
async def root():
    return {"message": "Robust RAG API", "version": "3.0.0", "status": "running"}

@app.get("/debug/state")
async def debug_state():
    """Always returns quickly with current state"""
    if not initialization_complete:
        return {
            "status": "initializing",
            "message": "System is initializing... Please wait.",
            "components": {k: v['status'] for k, v in components.items()},
            "stats": {}
        }
    
    # Count active components
    active = sum(1 for c in components.values() if c['status'] == 'active')
    total = len(components)
    
    # System is online if at least core components work
    core_active = (
        components['document_loader']['status'] == 'active' and
        components['embedding_model']['status'] == 'active' and
        components['vector_store']['status'] == 'active' and
        components['answer_generator']['status'] == 'active'
    )
    
    status = "online" if core_active else "degraded"
    
    comp_status = {}
    for name, comp in components.items():
        if comp['status'] == 'active':
            comp_status[name] = "✅ Active"
        elif comp['status'] == 'error':
            comp_status[name] = f"❌ Error: {comp['error'][:50]}"
        else:
            comp_status[name] = "⏳ Pending"
    
    stats = {}
    if components['vector_store']['instance']:
        stats['vector_store'] = components['vector_store']['instance'].get_stats()
    
    return {
        "status": status,
        "components": comp_status,
        "stats": {
            "active_components": f"{active}/{total}",
            **stats
        }
    }

@app.post('/upload', response_model=UploadResponse)
async def upload(file: UploadFile = File(...)):
    # Check required components
    if not initialization_complete:
        raise HTTPException(status_code=503, detail="System still initializing")
    
    if components['document_loader']['status'] != 'active':
        raise HTTPException(status_code=503, detail="Document loader not available")
    
    try:
        filename = sanitize_filename(file.filename)
        file_path = os.path.join(config.storage.documents_dir, filename)
        
        with open(file_path, 'wb') as f:
            shutil.copyfileobj(file.file, f)
        
        document = components['document_loader']['instance'].load(file_path)
        chunks = components['text_chunker']['instance'].chunk(
            document.content, 
            metadata={'doc_id': document.doc_id}
        )
        
        chunk_texts = [c.text for c in chunks]
        embeddings = components['embedding_model']['instance'].embed_batch(chunk_texts)
        
        components['vector_store']['instance'].add_documents(
            chunks=chunk_texts,
            embeddings=embeddings,
            metadata=[c.metadata for c in chunks],
            chunk_ids=[c.chunk_id for c in chunks]
        )
        
        components['vector_store']['instance'].save(config.storage.vector_store_dir)
        
        return UploadResponse(
            success=True,
            message=f"Uploaded '{filename}'",
            doc_id=document.doc_id,
            filename=filename,
            num_chunks=len(chunks)
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post('/query', response_model=SimpleQueryResponse)
async def query(request: SimpleQueryRequest):
    if not initialization_complete:
        raise HTTPException(status_code=503, detail="System still initializing")
    
    try:
        query_embedding = components['embedding_model']['instance'].embed(request.query)
        results = components['vector_store']['instance'].search(query_embedding, top_k=request.top_k)
        
        if not results:
            return SimpleQueryResponse(
                answer="No relevant information found.",
                query=request.query,
                sources=[]
            )
        
        response = components['answer_generator']['instance'].generate(
            query=request.query,
            context_chunks=results
        )
        
        return SimpleQueryResponse(
            answer=response['answer'],
            query=request.query,
            sources=results
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get('/documents', response_model=DocumentListResponse)
async def list_documents():
    if not initialization_complete:
        raise HTTPException(status_code=503, detail="System still initializing")
    
    documents = components['document_loader']['instance'].list_documents()
    return DocumentListResponse(
        documents=[DocumentInfo(**doc) for doc in documents],
        total=len(documents)
    )
