# Document Q&A with RAG

A small Retrieval-Augmented Generation chatbot that answers questions from your own PDFs and text files.

## Features

- Loads `.pdf`, `.txt`, and `.md` files from a local documents folder
- Splits documents into overlapping chunks for better retrieval
- Creates embeddings with OpenAI, Gemini, or Ollama
- Stores vectors in a persistent Chroma database
- Retrieves relevant chunks and injects them into a QA prompt
- Shows metadata-aware citations with file name, page number, and chunk id
- Runs as an interactive CLI chatbot

## Project Structure

```text
.
├── data/
│   └── documents/
├── src/
│   └── document_qa/
│       ├── chain.py
│       ├── cli.py
│       ├── config.py
│       └── ingest.py
├── .env.example
└── requirements.txt
```

## Setup

1. Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Create your environment file:

```bash
cp .env.example .env
```

4. Add your source documents to `data/documents/`.

## Provider Options

### OpenAI

Set:

```env
LLM_PROVIDER=openai
OPENAI_API_KEY=...
OPENAI_CHAT_MODEL=gpt-4o-mini
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
```

### Gemini

Set:

```env
LLM_PROVIDER=gemini
GOOGLE_API_KEY=...
GEMINI_CHAT_MODEL=gemini-2.5-flash
GEMINI_EMBEDDING_MODEL=models/gemini-embedding-001
```

Your Gemini API key comes from Google AI Studio.

### Ollama

Run Ollama locally and set:

```env
LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_CHAT_MODEL=llama3.1
OLLAMA_EMBEDDING_MODEL=nomic-embed-text
```

You will need local models such as:

```bash
ollama pull llama3.1
ollama pull nomic-embed-text
```

## Usage

### 1. Ingest Documents

Build or refresh the vector store:

```bash
PYTHONPATH=src python3 -m document_qa.cli ingest
```

Optional custom path:

```bash
PYTHONPATH=src python3 -m document_qa.cli ingest --source path/to/docs
```

### 2. Chat with Your Documents

Start the interactive chatbot:

```bash
PYTHONPATH=src python3 -m document_qa.cli chat
```

Ask a single question:

```bash
PYTHONPATH=src python3 -m document_qa.cli ask "What does the document say about refunds?"
```

## Core RAG Concepts Used

- `Document loaders`: `PyPDFLoader` and `TextLoader`
- `Text splitters`: `RecursiveCharacterTextSplitter`
- `Embeddings`: OpenAI, Gemini, or Ollama embeddings
- `Vector store`: Chroma persistence for semantic search
- `Retriever`: top-k similarity search
- `Retrieval chain`: retrieved chunks passed into a QA prompt
- `Prompt template`: grounded answer instructions with source context

## Notes

- Re-run `ingest` whenever your documents change.
- The chatbot is instructed to say when the answer is not in the retrieved context.
- Chroma data is stored under `storage/chroma/` by default.
