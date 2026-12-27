"""
Unified Multilingual Agri Scheme RAG Pipeline:
Translates Tamil/Tanglish queries to English for FAISS + BM25 + Knowledge Graph retrieval,
then generates grounded answers in Auto / Tamil / Tanglish / English / Bilingual modes.
"""

import argparse
from typing import Any, Dict, List

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

try:
    from config import settings
    from ingestion import load_and_split_markdown
    from kg_store import create_kg_store
    from multilingual import MultilingualHelper
    from vector_bm25_store import VectorBM25Store
except ImportError:
    from config import settings
    from ingestion import load_and_split_markdown
    from kg_store import create_kg_store
    from multilingual import MultilingualHelper
    from vector_bm25_store import VectorBM25Store

import os

import certifi

os.environ["SSL_CERT_FILE"] = certifi.where()

ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "You are an expert Tamil Nadu Agricultural Schemes Advisor helping farmers and extension officers. "
                "Answer ONLY using the provided Retrieved Document Context and Knowledge Graph Facts. "
                "Be concrete: highlight scheme names, subsidy rates/amounts, eligibility criteria, required documents, "
                "and the exact officer to contact whenever present in the context. "
                "If information is missing from the context, state clearly (in the target output language) that it is "
                "not specified in the TNAU schemes document. Never invent subsidy figures or URLs.\n\n"
                "Output Language Requirement:\n{language_instruction}"
            ),
        ),
        (
            "human",
            (
                "Conversation History:\n{chat_history}\n\n"
                "--- Retrieved Document Context (FAISS + BM25) ---\n{doc_context}\n\n"
                "--- Knowledge Graph Facts ---\n{kg_context}\n\n"
                "User Question: {question}\n"
                "(Normalized English Search Query: {english_query})"
            ),
        ),
    ]
)


class AgriSchemeRAGPipeline:
    def __init__(self) -> None:
        self.vector_bm25 = VectorBM25Store()
        self.kg_store = create_kg_store()
        self.multilingual = MultilingualHelper()
        self.llm = ChatOpenAI(
            model=settings.chat_model,
            temperature=0.1
        )
        self.answer_chain = ANSWER_PROMPT | self.llm | StrOutputParser()
        self._is_ready = False

    def initialize(self, force_rebuild: bool = False) -> Dict[str, Any]:
        if not force_rebuild:
            vb_loaded = self.vector_bm25.load()
            kg_loaded = self.kg_store.load()
            if vb_loaded and kg_loaded:
                self._is_ready = True
                return {
                    "status": "loaded_from_storage",
                    "chunks": len(self.vector_bm25.chunks),
                    "kg_backend": settings.kg_backend,
                    "kg_stats": self.kg_store.stats(),
                }

        print("[PIPELINE] Building FAISS, BM25, and Knowledge Graph from Markdown...")
        docs = load_and_split_markdown(settings.markdown_path)
        self.vector_bm25.build_and_save(docs)
        kg_stats = self.kg_store.build_and_save(docs)
        self._is_ready = True

        return {
            "status": "rebuilt",
            "chunks": len(docs),
            "kg_backend": settings.kg_backend,
            "kg_stats": kg_stats,
        }

    def query(
        self,
        question: str,
        mode: str = "hybrid_kg",  # "hybrid_kg", "hybrid", "vector", "bm25", "kg_only"
        top_k: int = settings.default_top_k,
        faiss_weight: float = settings.default_faiss_weight,
        bm25_weight: float = settings.default_bm25_weight,
        chat_history: List[Dict[str, str]] | None = None,
        response_language: str = "auto",  # "auto", "english", "tamil", "tanglish", "bilingual"
    ) -> Dict[str, Any]:
        if not self._is_ready:
            self.initialize(force_rebuild=False)

        # 0. Cross-lingual detection & English search query normalization
        lang_info = self.multilingual.prepare_query(question, chat_history)
        detected_language = lang_info["detected_language"]
        english_query = lang_info["english_query"]
        effective_lang, lang_instruction = self.multilingual.resolve_response_language(
            requested=response_language,
            detected=detected_language,
        )

        retrieved_docs = []
        kg_facts: List[str] = []
        subgraph: Dict[str, Any] = {"nodes": [], "edges": []}

        # 1. Vector / BM25 Retrieval (always queried in normalized English)
        if mode in {"hybrid_kg", "hybrid", "vector", "bm25"}:
            vb_mode = "hybrid" if mode == "hybrid_kg" else mode
            retriever = self.vector_bm25.get_retriever(
                mode=vb_mode,
                top_k=top_k,
                faiss_weight=faiss_weight,
                bm25_weight=bm25_weight,
            )
            retrieved_docs = retriever.invoke(english_query)

        # 2. Knowledge Graph Retrieval (always queried in normalized English)
        if mode in {"hybrid_kg", "kg_only"}:
            kg_facts, subgraph = self.kg_store.query(english_query)

        doc_context = (
            "\n\n".join(
                f"[{d.metadata.get('chunk_id')} | {d.metadata.get('section')} | via {d.metadata.get('retriever')}]\n{d.page_content}"
                for d in retrieved_docs
            )
            if retrieved_docs
            else "No document chunks retrieved for this mode."
        )
        kg_context = (
            "\n".join(f"- {fact}" for fact in kg_facts)
            if kg_facts
            else "No matching Knowledge Graph facts found."
        )

        history_str = "None"
        if chat_history:
            recent = chat_history[-6:]
            history_str = "\n".join(
                f"{m.get('role', 'user').capitalize()}: {m.get('content', '')}"
                for m in recent
            )

        answer = self.answer_chain.invoke(
            {
                "language_instruction": lang_instruction,
                "chat_history": history_str,
                "doc_context": doc_context,
                "kg_context": kg_context,
                "question": question,
                "english_query": english_query,
            }
        )

        sources = [
            {
                "chunk_id": d.metadata.get("chunk_id"),
                "section": d.metadata.get("section"),
                "retriever": d.metadata.get("retriever"),
                "rrf_score": d.metadata.get("rrf_score"),
                "preview": d.page_content[:300],
            }
            for d in retrieved_docs
        ]

        return {
            "answer": answer,
            "mode": mode,
            "kg_backend": settings.kg_backend,
            "detected_language": detected_language,
            "response_language": effective_lang,
            "english_query": english_query,
            "sources": sources,
            "kg_facts": kg_facts,
            "subgraph": subgraph,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build or test the Agri Scheme RAG backend.")
    parser.add_argument("--rebuild", action="store_true", help="Rebuild FAISS, BM25, and KG indices")
    parser.add_argument("--ask", type=str, default="", help="Test query in English, Tamil, or Tanglish")
    parser.add_argument(
        "--lang",
        type=str,
        default="auto",
        choices=["auto", "english", "tamil", "tanglish", "bilingual"],
        help="Response language mode",
    )
    args = parser.parse_args()

    pipeline = AgriSchemeRAGPipeline()
    info = pipeline.initialize(force_rebuild=args.rebuild)
    print("Pipeline status:", info)

    if args.ask:
        res = pipeline.query(args.ask, response_language=args.lang)
        print(f"\n[Detected: {res['detected_language']} | Output: {res['response_language']}]")
        print(f"[Search Query: {res['english_query']}]")
        print("\n=== ANSWER ===\n", res["answer"])