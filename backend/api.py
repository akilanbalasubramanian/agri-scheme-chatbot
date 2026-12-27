"""FastAPI server exposing the Agri Scheme Hybrid + Knowledge Graph RAG backend."""

import os
import sys
import certifi
import threading
import traceback
import multiprocessing
import signal
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, List, Literal, Optional
os.environ["SSL_CERT_FILE"] = certifi.where()
# Ensure both `backend/` and project root are on sys.path
BACKEND_DIR = Path(__file__).resolve().parent
ROOT_DIR = BACKEND_DIR.parent
for _p in (str(BACKEND_DIR), str(ROOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from config import settings
from rag_pipeline import AgriSchemeRAGPipeline

pipeline: Optional[AgriSchemeRAGPipeline] = None
startup_error: Optional[str] = None
_uvicorn_server = None


def get_pipeline() -> AgriSchemeRAGPipeline:
    global pipeline
    if pipeline is None:
        pipeline = AgriSchemeRAGPipeline()
    return pipeline


@asynccontextmanager
async def lifespan(app: FastAPI):
    global startup_error
    try:
        pipe = get_pipeline()
        status = pipe.initialize(force_rebuild=False)
        startup_error = None
        print("[API] Backend initialized:", status)
    except Exception as exc:
        startup_error = str(exc)
        print(f"[API WARN] Deferred initialization (call POST /ingest): {exc}")
    yield
    # Close Neo4j driver cleanly on exit if active
    if pipeline is not None and hasattr(pipeline.kg_store, "neo4j"):
        try:
            pipeline.kg_store.neo4j.close()
        except Exception:
            pass


app = FastAPI(
    title="Agri Scheme Hybrid + KG RAG API",
    version="1.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=2)
    mode: Literal["hybrid_kg", "hybrid", "vector", "bm25", "kg_only"] = "hybrid_kg"
    top_k: int = Field(default=5, ge=1, le=12)
    faiss_weight: float = Field(default=0.55, ge=0.0, le=1.0)
    bm25_weight: float = Field(default=0.45, ge=0.0, le=1.0)
    chat_history: List[Dict[str, str]] = Field(default_factory=list)
    response_language: Literal["auto", "english", "tamil", "tanglish", "bilingual"] = "auto"


@app.get("/health")
def health():
    pipe = pipeline
    if pipe is None:
        return {
            "status": "ok",
            "ready": False,
            "kg_backend": settings.kg_backend,
            "chunks_loaded": 0,
            "kg_stats": {"nodes": 0, "edges": 0},
            "error": startup_error,
        }
    return {
        "status": "ok",
        "ready": pipe._is_ready,
        "kg_backend": settings.kg_backend,
        "chunks_loaded": len(pipe.vector_bm25.chunks),
        "kg_stats": pipe.kg_store.stats(),
        "error": startup_error,
    }


@app.post("/ingest")
def ingest(force_rebuild: bool = True):
    global startup_error
    try:
        res = get_pipeline().initialize(force_rebuild=force_rebuild)
        startup_error = None
        return res
    except Exception as exc:
        startup_error = str(exc)
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/chat")
def chat(req: ChatRequest):
    try:
        return get_pipeline().query(
            question=req.question,
            mode=req.mode,
            top_k=req.top_k,
            faiss_weight=req.faiss_weight,
            bm25_weight=req.bm25_weight,
            chat_history=req.chat_history,
            response_language=req.response_language,
        )
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/graph/sample")
def graph_sample(limit: int = 40):
    try:
        return get_pipeline().kg_store.sample_subgraph(limit=limit)
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(exc))


def _stop_backend_process() -> None:
    """Stop the FastAPI worker and, if launched with --reload, its parent WatchFiles reloader."""
    print("[API] Shutdown signal received from frontend. Stopping backend...", flush=True)

    # If running as a Uvicorn --reload child worker, stop the parent reloader process too
    parent = multiprocessing.parent_process()
    if parent is not None and parent.pid:
        try:
            os.kill(parent.pid, signal.SIGTERM)
        except OSError:
            pass

    if _uvicorn_server is not None:
        _uvicorn_server.should_exit = True
        threading.Timer(1.0, lambda: os._exit(0)).start()
    else:
        os._exit(0)


@app.post("/shutdown")
def shutdown():
    """Stop the backend server cleanly after flushing this HTTP response."""
    threading.Timer(0.4, _stop_backend_process).start()
    return {"status": "shutting_down", "message": "Backend process is stopping."}


if __name__ == "__main__":
    import uvicorn

    config = uvicorn.Config(app, host="127.0.0.1", port=8000)
    _uvicorn_server = uvicorn.Server(config)
    _uvicorn_server.run()
