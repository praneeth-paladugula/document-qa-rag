from __future__ import annotations

import argparse
from pathlib import Path

from document_qa.chain import build_retrieval_chain
from document_qa.config import load_config
from document_qa.ingest import (
    build_vectorstore,
    load_documents,
    load_vectorstore,
    split_documents,
)


def run_ingest(source: str | None = None) -> None:
    config = load_config()
    source_dir = Path(source) if source else config.documents_dir
    documents = load_documents(source_dir)
    chunks = split_documents(documents, config)
    build_vectorstore(config, chunks)

    print(f"Loaded {len(documents)} document sections from {source_dir}")
    print(f"Created {len(chunks)} chunks")
    print(f"Persisted vector store to {config.chroma_persist_dir}")


def ask_question(question: str) -> None:
    config = load_config()
    vectorstore = load_vectorstore(config)
    chain = build_retrieval_chain(vectorstore, config)
    print_answer(chain.invoke({"input": question}))


def format_source_label(metadata: dict) -> str:
    file_name = metadata.get("file_name") or Path(metadata.get("source", "unknown")).name
    page_label = metadata.get("page_label", "n/a")
    chunk_id = metadata.get("chunk_id", "unknown")
    return f"{file_name} | page {page_label} | chunk {chunk_id}"


def print_answer(result: dict) -> None:
    print("\nAnswer:\n")
    print(result["answer"].strip())

    context = result.get("context", [])
    if context:
        print("\nSources:")
        seen = set()
        for doc in context:
            source_label = format_source_label(doc.metadata)
            if source_label not in seen:
                seen.add(source_label)
                print(f"- {source_label}")


def interactive_chat() -> None:
    config = load_config()
    vectorstore = load_vectorstore(config)
    chain = build_retrieval_chain(vectorstore, config)

    print("Document Q&A chatbot")
    print("Type 'exit' or 'quit' to stop.\n")

    while True:
        question = input("You: ").strip()
        if question.lower() in {"exit", "quit"}:
            print("Session ended.")
            return
        if not question:
            continue
        print_answer(chain.invoke({"input": question}))
        print()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Document Q&A chatbot with RAG")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser(
        "ingest", help="Load documents and build the vector store"
    )
    ingest_parser.add_argument(
        "--source",
        help="Optional source directory containing PDF, TXT, or MD files",
    )

    ask_parser = subparsers.add_parser("ask", help="Ask a single question")
    ask_parser.add_argument("question", help="Question to ask the chatbot")

    subparsers.add_parser("chat", help="Start an interactive chat session")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "ingest":
        run_ingest(args.source)
    elif args.command == "ask":
        ask_question(args.question)
    elif args.command == "chat":
        interactive_chat()


if __name__ == "__main__":
    main()
