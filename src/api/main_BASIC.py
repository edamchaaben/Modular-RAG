"""BASIC FastAPI - Only Essential Components for Fast Startup"""

import os
import sys
import shutil
from pathlib import Path
from typing import List, Optional
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Add src to path
src_path = Path(__file__).parent.parent
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

from modules.config import config
from modules.ingestion import DocumentLoader
from modules.chunking import TextChunker
from modules.embeddings import EmbeddingModel
from modules.retrieval import VectorStore
from modules.generation import AnswerGenerator
from utils.helpers import validate_file, sanitize_filename
from api.models import UploadResponse, QueryRequest, QueryResponse, DocumentListResponse, DeleteResponse, HealthResponse, DocumentInfo
from pydantic import BaseModel

class BasicQueryRequest(BaseModel):
    query: str
    top_k: int = 5

class BasicQueryResponse(BaseModel):
    answer: str
    query: str
    sources: List[dict]

# Create app
app = FastAPI(title="Basic RAG API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global components
document_loader = None
text_chunker = None
embedding_model = None
vector_store = None
answer_generator = None

def initialize_basic_components():
    """Initialize ONLY essential components"""
    global document_loader, text_chunker, embedding_model, vector_store, answer_generator
    
    logger.info("="*60)
    logger.info("BASIC RAG - Loading Essential Components Only")
    logger.info("="*60)
    
    try:
        # 1. Document Loader
        logger.info("1. DocumentLoader...")
        document_loader = DocumentLoader()
        
        # 2. Text Chunker
        logger.info("2. TextChunker...")
        text_chunker = TextChunker(
            chunk_size=config.chunking.chunk_size,
            chunk_overlap=config.chunking.chunk_overlap,
            strategy="fixed"
        )
        
        # 3. Embedding Model
        logger.info("3. EmbeddingModel...")
        embedding_model = EmbeddingModel(
model_name=config.embedding.model_name,
            device=config.embedding.device,
            batch_size=config.embedding.batch_size
        )
        
        # 4. Vector Store
        logger.info("4. VectorStore...")
        embedding_dim = embedding_model.get_embedding_dimension()
        vector_store = VectorStore(
            embedding_dimension=embedding_dim,
            index_type="flat",
            persist_dir=config.storage.vector_store_dir
        )
        
        # Load if exists
        vector_store_path = Path(config.storage.vector_store_dir)
        if (vector_store_path / "index.faiss").exists():
            vector_store.load(config.storage.vector_store_dir)
        
        # 5. Answer Generator
        logger.info("5. AnswerGenerator...")
        answer_generator = AnswerGenerator(
            model_name=config.generation.model_name,
            max_length=config.generation.max_length,
            temperature=config.generation.temperature,
            use_openai=config.generation.use_openai,
            openai_api_key=config.generation.openai_api_key
        )
        
        logger.info("="*60)
        logger.info("✓ BASIC RAG READY (5 components)")
        logger.info("="*60)
        
    except Exception as e:
        logger.error(f"ERROR: {e}")
        raise

@app.on_event("startup")
async def startup():
    logger.info("Starting BASIC RAG API...")
    initialize_basic_components()

@app.get("/")
async def root():
    return {"message": "Basic RAG API", "status": "running"}

@app.get("/debug/state")
async def debug_state():
    return {
        "status": "online",
        "components": {
            "document_loader": "✅ Active" if document_loader else "❌ Inactive",
            "text_chunker": "✅ Active" if text_chunker else "❌ Inactive",
            "embedding_model": "✅ Active" if embedding_model else "❌ Inactive",
            "vector_store": "✅ Active" if vector_store else "❌ Inactive",
            "answer_generator": "✅ Active" if answer_generator else "❌ Inactive",
        },
        "stats": {
            "vector_store": vector_store.get_stats() if vector_store else {},
            "config": {
                "embedding_model": config.embedding.model_name,
                "generation_model": config.generation.model_name,
            }
        }
    }

@app.post('/upload', response_model=UploadResponse)
async def upload(file: UploadFile = File(...)):
    try:
        filename = sanitize_filename(file.filename)
        file_path = os.path.join(config.storage.documents_dir, filename)
        
        with open(file_path, 'wb') as f:
            shutil.copyfileobj(file.file, f)
        
        is_valid, error_msg = validate_file(file_path)
        if not is_valid:
            os.remove(file_path)
            raise HTTPException(status_code=400, detail=error_msg)
        
        document = document_loader.load(file_path)
        chunks = text_chunker.chunk(document.content, metadata={'doc_id': document.doc_id})
        
        if not chunks:
            raise HTTPException(status_code=400, detail="No chunks generated")
        
        chunk_texts = [c.text for c in chunks]
        embeddings = embedding_model.embed_batch(chunk_texts)
        
        vector_store.add_documents(
            chunks=chunk_texts,
            embeddings=embeddings,
            metadata=[c.metadata for c in chunks],
            chunk_ids=[c.chunk_id for c in chunks]
        )
        
        vector_store.save(config.storage.vector_store_dir)
        
        return UploadResponse(
            success=True,
            message=f"Uploaded '{filename}'",
            doc_id=document.doc_id,
            filename=filename,
            num_chunks=len(chunks)
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post('/query', response_model=BasicQueryResponse)
async def query(request: BasicQueryRequest):
    try:
        query_embedding = embedding_model.embed(request.query)
        results = vector_store.search(query_embedding, top_k=request.top_k)
        
        if not results:
            return BasicQueryResponse(
                answer="No relevant information found.",
                query=request.query,
                sources=[]
            )
        
        response = answer_generator.generate(
            query=request.query,
            context_chunks=results
        )
        
        return BasicQueryResponse(
            answer=response['answer'],
            query=request.query,
            sources=results
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get('/documents', response_model=DocumentListResponse)
async def list_documents():
    try:
        documents = document_loader.list_documents()
        return DocumentListResponse(
            documents=[DocumentInfo(**doc) for doc in documents],
            total=len(documents)
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
