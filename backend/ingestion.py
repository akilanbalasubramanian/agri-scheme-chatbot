"""Markdown-aware chunker that preserves scheme hierarchy across table rows."""
import os 
import json
from pathlib import Path
from typing import List
import certifi
from langchain_core.documents import Document
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

from config import settings

os.environ["SSL_CERT_FILE"] = certifi.where()


def load_and_split_markdown(md_path: Path = settings.markdown_path) -> List[Document]:
    if not md_path.exists():
        raise FileNotFoundError(
            f"Markdown input not found at {md_path}. Run Step 1 scraper first."
        )

    raw_md = md_path.read_text(encoding="utf-8")

    headers_to_split_on = [
        ("#", "h1"),
        ("##", "h2"),
        ("###", "h3"),
    ]
    md_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=headers_to_split_on,
        strip_headers=False,
    )
    header_docs = md_splitter.split_text(raw_md)

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n|", "\n", ". ", " ", ""],
    )
    split_docs = text_splitter.split_documents(header_docs)

    enriched_docs: List[Document] = []
    for idx, doc in enumerate(split_docs):
        hierarchy = [
            doc.metadata.get("h1", "").strip(),
            doc.metadata.get("h2", "").strip(),
            doc.metadata.get("h3", "").strip(),
        ]
        section_path = " - ".join([h for h in hierarchy if h]) or "General Schemes"

        # Inject section header into content so BM25 & embeddings keep scheme context
        content = doc.page_content.strip()
        if not content.startswith(f"[Section: {section_path}]"):
            content = f"[Section: {section_path}]\n{content}"

        enriched_docs.append(
            Document(
                page_content=content,
                metadata={
                    "chunk_id": f"chunk_{idx:04d}",
                    "section": section_path,
                    "source": md_path.name,
                },
            )
        )

    return enriched_docs


def save_chunks(docs: List[Document], path: Path = settings.chunks_path) -> None:
    payload = [
        {"page_content": d.page_content, "metadata": d.metadata}
        for d in docs
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def load_chunks(path: Path = settings.chunks_path) -> List[Document]:
    if not path.exists():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [
        Document(page_content=item["page_content"], metadata=item["metadata"])
        for item in raw
    ]