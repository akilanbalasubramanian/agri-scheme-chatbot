"""
FAISS Dense Vector Store + BM25 Sparse Retriever + Weighted RRF Hybrid Search.
Uses faiss-cpu, rank-bm25, langchain-core, and langchain-openai directly
(zero dependency on sunset langchain-community).
"""
import os
import re
from pathlib import Path
from typing import Any, Dict, List
import certifi
import faiss
import numpy as np
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_openai import OpenAIEmbeddings
from pydantic import ConfigDict
from rank_bm25 import BM25Okapi

from config import settings
from ingestion import load_chunks, save_chunks

os.environ["SSL_CERT_FILE"] = certifi.where()


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class HybridRRFRetriever(BaseRetriever):
    """LangChain v1-compatible Hybrid Retriever using Weighted Reciprocal Rank Fusion."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    faiss_index: Any
    bm25_index: BM25Okapi
    embeddings: OpenAIEmbeddings
    chunks: List[Document]
    top_k: int = 5
    faiss_weight: float = 0.55
    bm25_weight: float = 0.45
    rrf_k: int = 60
    mode: str = "hybrid"  # "hybrid", "vector", "bm25"

    def _search_faiss(self, query: str, k: int) -> List[Document]:
        if not self.chunks or self.faiss_index is None:
            return []
        k = min(k, len(self.chunks))
        q_vec = np.ascontiguousarray(
            [self.embeddings.embed_query(query)], dtype="float32"
        )
        faiss.normalize_L2(q_vec)
        scores, indices = self.faiss_index.search(q_vec, k)

        results: List[Document] = []
        for idx, score in zip(indices[0], scores[0]):
            if 0 <= idx < len(self.chunks):
                doc = self.chunks[idx]
                results.append(
                    Document(
                        page_content=doc.page_content,
                        metadata={
                            **doc.metadata,
                            "vector_score": round(float(score), 4),
                            "retriever": "faiss",
                        },
                    )
                )
        return results

    def _search_bm25(self, query: str, k: int) -> List[Document]:
        if not self.chunks:
            return []
        k = min(k, len(self.chunks))
        scores = self.bm25_index.get_scores(_tokenize(query))
        top_indices = np.argsort(scores)[::-1][:k]

        results: List[Document] = []
        for idx in top_indices:
            doc = self.chunks[int(idx)]
            results.append(
                Document(
                    page_content=doc.page_content,
                    metadata={
                        **doc.metadata,
                        "bm25_score": round(float(scores[int(idx)]), 4),
                        "retriever": "bm25",
                    },
                )
            )
        return results

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun | None = None,
    ) -> List[Document]:
        if self.mode == "vector":
            return self._search_faiss(query, self.top_k)

        if self.mode == "bm25":
            return self._search_bm25(query, self.top_k)

        fetch_k = max(self.top_k * 2, 8)
        faiss_docs = self._search_faiss(query, fetch_k)
        bm25_docs = self._search_bm25(query, fetch_k)

        rrf_scores: Dict[str, float] = {}
        doc_map: Dict[str, Document] = {}
        hit_sources: Dict[str, List[str]] = {}

        def _accumulate(docs: List[Document], weight: float, label: str) -> None:
            for rank, doc in enumerate(docs, start=1):
                key = doc.metadata.get("chunk_id") or doc.page_content[:120]
                rrf_scores[key] = rrf_scores.get(key, 0.0) + weight / (self.rrf_k + rank)
                doc_map[key] = doc
                hit_sources.setdefault(key, [])
                if label not in hit_sources[key]:
                    hit_sources[key].append(label)

        _accumulate(faiss_docs, self.faiss_weight, "faiss")
        _accumulate(bm25_docs, self.bm25_weight, "bm25")

        ranked_keys = sorted(
            rrf_scores, key=lambda k: rrf_scores[k], reverse=True
        )[: self.top_k]

        results: List[Document] = []
        for key in ranked_keys:
            doc = doc_map[key]
            results.append(
                Document(
                    page_content=doc.page_content,
                    metadata={
                        **doc.metadata,
                        "rrf_score": round(rrf_scores[key], 5),
                        "retriever": "+".join(hit_sources[key]),
                    },
                )
            )
        return results


class VectorBM25Store:
    """Manages building, persisting, and querying native FAISS + BM25 indices."""

    def __init__(self) -> None:
        self.embeddings = OpenAIEmbeddings(
            model=settings.embedding_model
        )
        self.index_file: Path = settings.faiss_dir / "index.faiss"
        self.faiss_index: Any = None
        self.bm25_index: BM25Okapi | None = None
        self.chunks: List[Document] = []

    def build_and_save(self, docs: List[Document]) -> None:
        if not docs:
            raise ValueError("No document chunks provided to build FAISS/BM25 index.")

        self.chunks = docs
        save_chunks(docs, settings.chunks_path)

        texts = [d.page_content for d in docs]
        vectors = np.ascontiguousarray(
            self.embeddings.embed_documents(texts), dtype="float32"
        )
        faiss.normalize_L2(vectors)

        self.faiss_index = faiss.IndexFlatIP(vectors.shape[1])
        self.faiss_index.add(vectors)

        settings.faiss_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.faiss_index, str(self.index_file))

        self.bm25_index = BM25Okapi([_tokenize(t) for t in texts])

    def load(self) -> bool:
        if not self.index_file.exists() or not settings.chunks_path.exists():
            return False
        self.chunks = load_chunks(settings.chunks_path)
        if not self.chunks:
            return False

        self.faiss_index = faiss.read_index(str(self.index_file))
        if self.faiss_index.ntotal != len(self.chunks):
            return False

        self.bm25_index = BM25Okapi([_tokenize(d.page_content) for d in self.chunks])
        return True

    def get_retriever(
        self,
        mode: str = "hybrid",
        top_k: int = settings.default_top_k,
        faiss_weight: float = settings.default_faiss_weight,
        bm25_weight: float = settings.default_bm25_weight,
    ) -> HybridRRFRetriever:
        if self.faiss_index is None or self.bm25_index is None:
            if not self.load():
                raise RuntimeError("FAISS/BM25 index not found. Run ingestion first.")

        return HybridRRFRetriever(
            faiss_index=self.faiss_index,
            bm25_index=self.bm25_index,
            embeddings=self.embeddings,
            chunks=self.chunks,
            top_k=top_k,
            faiss_weight=faiss_weight,
            bm25_weight=bm25_weight,
            mode=mode,
        )