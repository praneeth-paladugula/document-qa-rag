from __future__ import annotations

import shutil
from collections import defaultdict
from pathlib import Path

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings,
)
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from document_qa.config import AppConfig

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}


def discover_files(source_dir: Path) -> list[Path]:
    return sorted(
        path
        for path in source_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def load_documents(source_dir: Path) -> list[Document]:
    files = discover_files(source_dir)
    if not files:
        raise FileNotFoundError(
            f"No supported documents found in '{source_dir}'. "
            f"Supported extensions: {', '.join(sorted(SUPPORTED_EXTENSIONS))}."
        )

    documents: list[Document] = []
    for path in files:
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            loader = PyPDFLoader(str(path))
        else:
            loader = TextLoader(str(path), encoding="utf-8")
        loaded_documents = loader.load()
        for document in loaded_documents:
            page = document.metadata.get("page")
            page_number = page + 1 if isinstance(page, int) else None
            document.metadata["file_name"] = path.name
            document.metadata["page_number"] = page_number
        documents.extend(loaded_documents)
    return documents


def split_documents(documents: list[Document], config: AppConfig) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
    )
    chunks = splitter.split_documents(documents)
    chunk_counters: dict[tuple[str, int | None], int] = defaultdict(int)

    for chunk in chunks:
        source = chunk.metadata.get("source", "unknown")
        file_name = chunk.metadata.get("file_name") or Path(source).name
        page_number = chunk.metadata.get("page_number")
        counter_key = (str(source), page_number)
        chunk_counters[counter_key] += 1
        chunk_index = chunk_counters[counter_key]

        page_label = str(page_number) if page_number is not None else "n/a"
        chunk_id = f"{Path(file_name).stem}-p{page_label}-c{chunk_index:03d}"

        chunk.metadata["file_name"] = file_name
        chunk.metadata["page_number"] = page_number
        chunk.metadata["page_label"] = page_label
        chunk.metadata["chunk_index"] = chunk_index
        chunk.metadata["chunk_id"] = chunk_id

    return chunks


def get_embeddings(config: AppConfig):
    if config.provider == "openai":
        if not config.openai_api_key:
            raise ValueError("OPENAI_API_KEY is required when LLM_PROVIDER=openai.")
        return OpenAIEmbeddings(
            model=config.openai_embedding_model,
            api_key=config.openai_api_key,
        )

    if config.provider == "gemini":
        if not config.google_api_key:
            raise ValueError(
                "GOOGLE_API_KEY is required when LLM_PROVIDER=gemini."
            )
        return GoogleGenerativeAIEmbeddings(
            model=config.gemini_embedding_model,
            google_api_key=config.google_api_key,
        )

    return OllamaEmbeddings(
        model=config.ollama_embedding_model,
        base_url=config.ollama_base_url,
    )


def get_chat_model(config: AppConfig):
    if config.provider == "openai":
        if not config.openai_api_key:
            raise ValueError("OPENAI_API_KEY is required when LLM_PROVIDER=openai.")
        return ChatOpenAI(
            model=config.openai_chat_model,
            api_key=config.openai_api_key,
            temperature=0,
        )

    if config.provider == "gemini":
        if not config.google_api_key:
            raise ValueError(
                "GOOGLE_API_KEY is required when LLM_PROVIDER=gemini."
            )
        return ChatGoogleGenerativeAI(
            model=config.gemini_chat_model,
            google_api_key=config.google_api_key,
            temperature=0,
        )

    return ChatOllama(
        model=config.ollama_chat_model,
        base_url=config.ollama_base_url,
        temperature=0,
    )


def build_vectorstore(config: AppConfig, documents: list[Document]) -> Chroma:
    if config.chroma_persist_dir.exists():
        shutil.rmtree(config.chroma_persist_dir)
    config.chroma_persist_dir.mkdir(parents=True, exist_ok=True)
    embeddings = get_embeddings(config)
    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=str(config.chroma_persist_dir),
    )
    return vectorstore


def load_vectorstore(config: AppConfig) -> Chroma:
    if not config.chroma_persist_dir.exists():
        raise FileNotFoundError(
            f"Vector store not found at '{config.chroma_persist_dir}'. Run ingest first."
        )

    return Chroma(
        persist_directory=str(config.chroma_persist_dir),
        embedding_function=get_embeddings(config),
    )
