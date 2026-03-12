from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class AppConfig:
    provider: str
    documents_dir: Path
    chroma_persist_dir: Path
    chunk_size: int
    chunk_overlap: int
    retriever_k: int
    openai_api_key: str | None
    openai_chat_model: str
    openai_embedding_model: str
    google_api_key: str | None
    gemini_chat_model: str
    gemini_embedding_model: str
    ollama_base_url: str
    ollama_chat_model: str
    ollama_embedding_model: str


def load_config() -> AppConfig:
    load_dotenv()

    provider = os.getenv("LLM_PROVIDER", "openai").strip().lower()
    if provider not in {"openai", "ollama", "gemini"}:
        raise ValueError("LLM_PROVIDER must be 'openai', 'ollama', or 'gemini'.")

    return AppConfig(
        provider=provider,
        documents_dir=Path(os.getenv("DOCUMENTS_DIR", "data/documents")),
        chroma_persist_dir=Path(os.getenv("CHROMA_PERSIST_DIR", "storage/chroma")),
        chunk_size=int(os.getenv("CHUNK_SIZE", "1200")),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "200")),
        retriever_k=int(os.getenv("RETRIEVER_K", "4")),
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        openai_chat_model=os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini"),
        openai_embedding_model=os.getenv(
            "OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"
        ),
        google_api_key=os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"),
        gemini_chat_model=os.getenv("GEMINI_CHAT_MODEL", "gemini-2.5-flash"),
        gemini_embedding_model=os.getenv(
            "GEMINI_EMBEDDING_MODEL", "models/gemini-embedding-001"
        ),
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        ollama_chat_model=os.getenv("OLLAMA_CHAT_MODEL", "llama3.1"),
        ollama_embedding_model=os.getenv(
            "OLLAMA_EMBEDDING_MODEL", "nomic-embed-text"
        ),
    )
