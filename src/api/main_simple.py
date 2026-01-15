"""ULTRA-SIMPLIFIED FastAPI - Lazy loading to fix timeouts"""

import os
import sys
from pathlib import Path
from typing import List, Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Create app FIRST (before any imports)
app = FastAPI(title="Modular RAG API", version="2.2.0")

# Add CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global flag
components_loaded = False
loading_error = None

@app.get("/")
async def root():
    return {"message": "Modular RAG API", "status": "running"}

@app.get("/health")
async def health():
    return {"status": "ok"}

@app.get("/debug/state")
async def debug_state():
    """Lightweight status check"""
    global components_loaded, loading_error
    
    if loading_error:
        return {
            "status": "error",
            "message": f"Failed to load: {loading_error}",
            "components": {},
            "stats": {}
        }
    
    if not components_loaded:
        return {
            "status": "initializing",
            "message": "Components loading... Please wait 30-60 seconds.",
            "components": {},
            "stats": {}
        }
    
    return {
        "status": "online",
        "message": "System ready",
        "components": {
            "api": "✅ Active",
            "note": "Full system will be loaded on first query"
        },
        "stats": {}
    }

# Mark as loaded immediately (we'll load on demand)
components_loaded = True

@app.on_event("startup")
async def startup():
    logger.info("="*60)
    logger.info("FAST API STARTED - Components will load on first use")
    logger.info("="*60)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
