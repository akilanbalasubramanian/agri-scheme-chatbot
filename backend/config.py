"""Centralized configuration for the Agri Scheme Hybrid + KG RAG backend."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent

import os

import certifi

os.environ["SSL_CERT_FILE"] = certifi.where()

load_dotenv()

@dataclass(frozen=True)
class Settings:
    
    # OpenAI
    chat_model: str = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
    embedding_model: str = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")

    # Input & storage paths
    markdown_path: Path = BASE_DIR / "data" / "agri_schemes.md"
    storage_dir: Path = BASE_DIR / "storage"
    faiss_dir: Path = BASE_DIR / "storage" / "faiss_index"
    chunks_path: Path = BASE_DIR / "storage" / "chunks.json"
    nx_graph_path: Path = BASE_DIR / "storage" / "kg_graph.json"

    # Chunking
    chunk_size: int = 900
    chunk_overlap: int = 150

    # Retrieval defaults
    default_top_k: int = 5
    default_faiss_weight: float = 0.55
    default_bm25_weight: float = 0.45

    # Knowledge Graph settings ("networkx" or "neo4j")
    kg_backend: str = os.getenv("KG_BACKEND", "networkx").strip().lower()
    neo4j_uri: str = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    neo4j_username: str = os.getenv("NEO4J_USERNAME", "neo4j")
    neo4j_password: str = os.getenv("NEO4J_PASSWORD", "")


settings = Settings()
settings.storage_dir.mkdir(parents=True, exist_ok=True)