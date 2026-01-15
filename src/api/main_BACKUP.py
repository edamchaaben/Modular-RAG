"""FastAPI application for the Modular RAG system"""

import os
import sys
import shutil
from pathlib import Path
from typing import List, Optional
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import logging

# Add src directory to path if not already there
src_path = Path(__file__).parent.parent
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

# Import modules
from modules.config import config
from modules.ingestion import DocumentLoader
from modules.chunking import TextChunker
from modules.embeddings import EmbeddingModel
from modules.retrieval import VectorStore
from modules.generation import AnswerGenerator

# Import Advanced Modules
from modules.graph_rag import GraphRAG
from modules.hybrid_retriever import HybridRetriever
from modules.thinking_module import ThinkingModule
from modules.history_module import ConversationHistory
from modules.review_module import ReviewModule
from modules.elimination_module import EliminationModule
from modules.evaluation import RAGEvaluator

from utils.helpers import validate_file, sanitize_filename
from api.models import (
    UploadResponse,
    QueryRequest,
    QueryResponse,
    DocumentListResponse,
    DeleteResponse,
    HealthResponse,
    DocumentInfo
)
from pydantic import BaseModel

# Extended Models
class AdvancedQueryRequest(BaseModel):
    query: str
    top_k: int = 5
    similarity_threshold: float = 0.5
    mode: str = "hybrid"  # vector, graph, hybrid
    enable_thinking: bool = True
    enable_review: bool = True
    session_id: Optional[str] = None

class AdvancedQueryResponse(BaseModel):
    answer: str
    query: str
    num_sources: int
    sources: List[dict]
    thinking_process: Optional[str] = None
    review_feedback: Optional[dict] = None
    mode: str

# Setup logging
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Modular Advanced RAG API",
    description="Advanced RAG system with Graph RAG, Hybrid Retrieval, and Reasoning",
    version="2.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize RAG components (lazy loading)
document_loader = None
text_chunker = None
embedding_model = None
vector_store = None
answer_generator = None

# Advanced components
graph_rag = None
hybrid_retriever = None
thinking_module = None
review_module = None
elimination_module = None
history_module = None

def initialize_components():
    """Initialize RAG components"""
    global document_loader, text_chunker, embedding_model, vector_store, answer_generator
    global graph_rag, hybrid_retriever, thinking_module, review_module, elimination_module, history_module
    
    # Check if any core component is missing
    if document_loader is None or graph_rag is None or vector_store is None:
        logger.info("Initializing RAG components...")
        
        try:
            # 1. Core Components
            if document_loader is None:
                document_loader = DocumentLoader()
                
                # Load existing documents
                documents_dir = Path(config.storage.documents_dir)
                if documents_dir.exists():
                    for file_path in documents_dir.glob("*"):
                        if file_path.is_file() and file_path.suffix.lower() in {'.pdf', '.txt', '.docx'}:
                            try:
                                document_loader.load(str(file_path))
                            except Exception as e:
                                logger.warning(f"Could not load {file_path.name}: {e}")
            
            if text_chunker is None:
                text_chunker = TextChunker(
                    chunk_size=config.chunking.chunk_size,
                    chunk_overlap=config.chunking.chunk_overlap,
                    strategy="pdf_aware"
                )
            
            if embedding_model is None:
                embedding_model = EmbeddingModel(
                    model_name=config.embedding.model_name,
                    device=config.embedding.device,
                    batch_size=config.embedding.batch_size
                )
            
            # Vector Store
            if vector_store is None:
                embedding_dim = embedding_model.get_embedding_dimension()
                vector_store = VectorStore(
                    embedding_dimension=embedding_dim,
                    index_type="flat",
                    persist_dir=config.storage.vector_store_dir
                )
                
                # Load existing vector store
                vector_store_path = Path(config.storage.vector_store_dir)
                if vector_store_path.exists() and (vector_store_path / "index.faiss").exists():
                    try:
                        vector_store.load(config.storage.vector_store_dir)
                        logger.info("Vector store loaded successfully")
                    except Exception as e:
                        logger.warning(f"Could not load vector store: {e}")

            if answer_generator is None:
                answer_generator = AnswerGenerator(
                    model_name=config.generation.model_name,
                    max_length=config.generation.max_length,
                    temperature=config.generation.temperature,
                    use_openai=config.generation.use_openai,
                    openai_api_key=config.generation.openai_api_key
                )
            
            # 2. Advanced Components
            
            # Graph RAG
            if graph_rag is None:
                graph_rag = GraphRAG(persist_dir=str(Path(config.storage.vector_store_dir) / "graph"))
                if os.path.exists(str(Path(config.storage.vector_store_dir) / "graph" / "graph.pkl")):
                     try:
                         graph_rag.load()
                         logger.info("Graph RAG loaded successfully")
                     except Exception as e:
                         logger.warning(f"Could not load Graph RAG: {e}")

            # Hybrid Retriever
            if hybrid_retriever is None:
                hybrid_retriever = HybridRetriever(
                    vector_store=vector_store,
                    graph_rag=graph_rag,
                    mode="hybrid"
                )
            
            # Modules
            if thinking_module is None:
                thinking_module = ThinkingModule(answer_generator)
            if review_module is None:
                review_module = ReviewModule(answer_generator)
            if elimination_module is None:
                elimination_module = EliminationModule(embedding_model)
            if history_module is None:
                history_module = ConversationHistory(persist_path=str(Path(config.storage.vector_store_dir) / "history.json"))
            
            logger.info("All Advanced RAG components initialized")
            
        except Exception as e:
            import traceback
            error_trace = traceback.format_exc()
            logger.error(f"CRITICAL ERROR initializing components: {e}\n{error_trace}")
            # Reset to None to allow retry
            document_loader = None
            graph_rag = None
            raise e

@app.get("/debug/state")
async def debug_state():
    """Debug endpoint to check component states"""
    return {
        "document_loader": str(document_loader) if document_loader else "None",
        "text_chunker": str(text_chunker) if text_chunker else "None",
        "embedding_model": str(embedding_model) if embedding_model else "None",
        "vector_store": str(vector_store) if vector_store else "None",
        "graph_rag": str(graph_rag) if graph_rag else "None",
        "hybrid_retriever": str(hybrid_retriever) if hybrid_retriever else "None",
        "pyvis_installed": "pyvis" in sys.modules
    }


@app.on_event("startup")
async def startup_event():
    """Initialize components on startup"""
    initialize_components()


@app.on_event("shutdown")
async def shutdown_event():
    """Save state on shutdown"""
    if vector_store is not None:
        vector_store.save(config.storage.vector_store_dir)
    if graph_rag is not None:
        graph_rag.save()
    if history_module is not None:
        history_module.save()
    logger.info("System state saved")


@app.get('/health', response_model=HealthResponse)
def health():
    """Health check endpoint"""
    stats = None
    if vector_store is not None:
        stats = vector_store.get_stats()
        if graph_rag:
            stats['graph_stats'] = graph_rag.get_stats()
    
    return HealthResponse(
        status='ok',
        vector_store_stats=stats
    )


@app.post('/upload', response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)):
    """Upload and process a document (Vector + Graph)"""
    try:
        initialize_components()
        
        # Save file
        filename = sanitize_filename(file.filename)
        file_path = os.path.join(config.storage.documents_dir, filename)
        
        with open(file_path, 'wb') as f:
            shutil.copyfileobj(file.file, f)
        
        # Validate
        is_valid, error_msg = validate_file(file_path)
        if not is_valid:
            os.remove(file_path)
            raise HTTPException(status_code=400, detail=error_msg)
        
        # Load
        document = document_loader.load(file_path)
        
        # Chunk (PDF Aware)
        chunks = text_chunker.chunk(
            document.content,
            metadata={'doc_id': document.doc_id, **document.metadata}
        )
        
        if not chunks:
            raise HTTPException(status_code=400, detail="No chunks generated")
        
        # Embed
        chunk_texts = [chunk.text for chunk in chunks]
        embeddings = embedding_model.embed_batch(chunk_texts)
        
        # Add to Vector Store
        vector_store.add_documents(
            chunks=chunk_texts,
            embeddings=embeddings,
            metadata=[chunk.metadata for chunk in chunks],
            chunk_ids=[chunk.chunk_id for chunk in chunks]
        )
        
        # Add to Graph RAG
        graph_rag.add_document_to_graph(
            doc_id=document.doc_id,
            chunks=chunks,
            embeddings=embeddings,
            metadata=document.metadata
        )
        
        # Save states
        vector_store.save(config.storage.vector_store_dir)
        graph_rag.save()
        
        return UploadResponse(
            success=True,
            message=f"Document '{filename}' processed (Vector + Graph)",
            doc_id=document.doc_id,
            filename=filename,
            num_chunks=len(chunks)
        )
    
    except Exception as e:
        logger.error(f"Error uploading: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post('/query', response_model=AdvancedQueryResponse)
async def query(request: AdvancedQueryRequest):
    """Advanced Query Pipeline"""
    try:
        initialize_components()
        
        # 1. Set Retrieval Mode
        hybrid_retriever.set_mode(request.mode)
        
        # 2. Generate Embedding
        query_embedding = embedding_model.embed(request.query)
        
        # 3. Retrieve
        raw_chunks = hybrid_retriever.retrieve(
            query_embedding=query_embedding,
            top_k=request.top_k * 2, # Retrieve more for filtering
            similarity_threshold=request.similarity_threshold
        )
        
        # 4. Filter (Elimination Module)
        filtered_chunks = elimination_module.filter_chunks(
            query=request.query,
            chunks=raw_chunks,
            threshold=request.similarity_threshold
        )
        
        # Deduplicate
        unique_chunks = elimination_module.remove_duplicates(filtered_chunks)
        final_chunks = unique_chunks[:request.top_k]
        
        if not final_chunks:
            return AdvancedQueryResponse(
                answer="I couldn't find any relevant information.",
                query=request.query,
                num_sources=0,
                sources=[],
                mode=request.mode
            )
        
        # 5. Thinking (Optional)
        thinking_process = None
        if request.enable_thinking:
            strategy = thinking_module.reflect(request.query, final_chunks)
            thinking_process = thinking_module.think_aloud(strategy)
        
        # 6. Generate Answer
        response = answer_generator.generate(
            query=request.query,
            context_chunks=final_chunks
        )
        answer = response['answer']
        
        # 7. Review (Optional)
        review_feedback = None
        if request.enable_review:
            review_result = review_module.review_answer(request.query, answer, final_chunks)
            review_feedback = {
                'approved': review_result['approved'],
                'feedback': review_result['feedback'],
                'confidence': review_result['checks']['confidence_score']
            }
            
            # If rejected, maybe append warning? (For now just returning feedback)
        
        # 8. Update History
        history_module.add_turn(request.query, answer, final_chunks)
        
        return AdvancedQueryResponse(
            answer=answer,
            query=request.query,
            num_sources=len(final_chunks),
            sources=final_chunks,
            thinking_process=thinking_process,
            review_feedback=review_feedback,
            mode=request.mode
        )
    
    except Exception as e:
        logger.error(f"Error querying: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get('/documents', response_model=DocumentListResponse)
async def list_documents():
    """List documents"""
    try:
        initialize_components()
        documents = document_loader.list_documents()
        return DocumentListResponse(
            documents=[DocumentInfo(**doc) for doc in documents],
            total=len(documents)
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete('/documents/{doc_id}', response_model=DeleteResponse)
async def delete_document(doc_id: str):
    """Delete document"""
    try:
        initialize_components()
        
        # Delete from vector store
        chunks_deleted = vector_store.delete_document(doc_id)
        
        # Delete from loader
        if doc_id in document_loader.loaded_documents:
            del document_loader.loaded_documents[doc_id]
            
        # Save
        vector_store.save(config.storage.vector_store_dir)
        
        return DeleteResponse(
            success=True,
            message=f"Document deleted",
            chunks_deleted=chunks_deleted
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

from fastapi.responses import HTMLResponse

@app.get("/graph/visualize", response_class=HTMLResponse)
async def visualize_graph():
    """Generate and return graph visualization"""
    try:
        initialize_components()
        if not graph_rag:
            raise HTTPException(status_code=404, detail="Graph RAG not initialized")
            
        # Generate visualization
        output_path = os.path.join(config.storage.vector_store_dir, "graph_viz.html")
        graph_rag.visualize_graph(output_path=output_path, max_nodes=500)
        
        # Read and return HTML
        if os.path.exists(output_path):
            with open(output_path, 'r', encoding='utf-8') as f:
                html_content = f.read()
            return HTMLResponse(content=html_content, status_code=200)
        else:
            raise HTTPException(status_code=500, detail="Failed to generate visualization")
            
    except Exception as e:
        logger.error(f"Error visualizing graph: {e}")
        raise HTTPException(status_code=500, detail=str(e))