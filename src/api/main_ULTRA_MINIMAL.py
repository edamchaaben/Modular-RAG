"""ULTRA MINIMAL - Just FastAPI, NO heavy imports"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import time

app = FastAPI(title="Ultra Minimal Test", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

startup_time = time.time()

@app.get("/")
async def root():
    uptime = time.time() - startup_time
    return {
        "message": "Ultra Minimal API",
        "status": "running",
        "uptime_seconds": round(uptime, 2)
    }

@app.get("/debug/state")
async def debug_state():
    """This should respond INSTANTLY"""
    return {
        "status": "online",
        "message": "Ultra minimal version - no RAG components loaded",
        "components": {
            "fastapi": "✅ Active",
            "cors": "✅ Active"
        },
        "stats": {
            "uptime": f"{round(time.time() - startup_time, 2)}s"
        }
    }

@app.get("/test")
async def test():
    """Quick response test"""
    return {"test": "ok", "timestamp": time.time()}

print("="*60)
print("ULTRA MINIMAL API STARTED")
print("This has NO heavy imports - should start in 1-2 seconds")
print("="*60)
