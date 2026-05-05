# Legal RAG Pipeline

This folder now contains a production-oriented Retrieval-Augmented Generation pipeline for legal and compliance-style document collections. It supports:

- Multiple source types: `pdf`, `txt`, `docx`, `csv`, `png/jpg/jpeg/tiff/bmp`
- Offline mode: local Qdrant storage, sentence-transformers embeddings, llama.cpp generation
- Online mode: OpenAI embeddings and OpenAI response generation
- Grounded answers with inline citations and structured source metadata
- FastAPI API and CLI for ingestion and querying
- A React frontend for uploads, cited chat, and session-based memory

## Architecture

```text
Ingest
  -> Parse source files
  -> OCR images and scanned PDF pages when needed
  -> Chunk with overlap and metadata
  -> Dense embeddings
  -> Vector index in Qdrant
  -> Keyword index in SQLite FTS5

Query
  -> Embed user question
  -> Dense retrieval
  -> Keyword retrieval
  -> Reciprocal-rank fusion
  -> Prompt with labeled evidence blocks
  -> LLM answer with citations
```

## Project Layout

```text
rag_pipeline/
├── config/
│   └── settings.example.yaml
├── frontend/
│   ├── public/
│   └── src/
├── src/legal_rag/
│   ├── api.py
│   ├── chunking.py
│   ├── citations.py
│   ├── cli.py
│   ├── models.py
│   ├── parsing.py
│   ├── service.py
│   ├── settings.py
│   ├── providers/
│   │   ├── embeddings.py
│   │   └── llms.py
│   └── store/
│       ├── keyword_store.py
│       └── qdrant_store.py
├── tests/
├── legal_rag_pipeline.md
└── pyproject.toml
```

## Python Version

Use Python `3.10` or `3.11`. The code is written conservatively, but the recommended dependency stack for FastAPI, sentence-transformers, and llama.cpp is much healthier on 3.10+ than on the repo's current Python 3.9 environment.

## Install

Create a dedicated environment inside `rag_pipeline`:

```bash
cd /Users/thej/Projects/python-poc/rag_pipeline
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip setuptools wheel
pip install -e ".[api,local,ocr,openai]"
```

If you only want offline mode:

```bash
pip install -e ".[api,local,ocr]"
```

If you only want OpenAI-backed generation and embeddings:

```bash
pip install -e ".[api,openai,ocr]"
```

## Configuration

Copy `config/settings.example.yaml` to `config/settings.yaml` and adjust the providers you want.

### Local mode

Set:

- `embeddings.provider: local`
- `llm.provider: local`
- `llm.local_model_path` to your `.gguf` model

Recommended local models:

- Embeddings: `BAAI/bge-small-en-v1.5` or `BAAI/bge-base-en-v1.5`
- LLM for 8 GB Macs: `gemma-3-4b-it-q4_0.gguf`
- LLM for larger Macs: Llama 3.1 8B Instruct GGUF via `llama.cpp`

Safer defaults for 8 GB Macs in this repo:

- `batch_size: 8`
- `local_n_ctx: 2048`
- `max_output_tokens: 400`
- `local_chat_format: gemma`

### OpenAI mode

Set:

- `embeddings.provider: openai`
- `llm.provider: openai`
- `OPENAI_API_KEY` in your environment

Default verified OpenAI model IDs in this project:

- Embeddings: `text-embedding-3-small`
- Generation: `gpt-4.1-mini`

## Run the API

```bash
legal-rag serve --config ./config/settings.yaml --host 0.0.0.0 --port 8000
```

Key endpoints:

- `POST /v1/ingest/path`
- `POST /v1/ingest/files`
- `POST /v1/query`
- `DELETE /v1/sessions/{session_id}`
- `GET /v1/stats`
- `GET /health`

`POST /v1/query` accepts an optional `session_id`. When present, the backend keeps a short in-memory history for that session and includes recent turns in later queries. This memory is runtime-only and resets if the API server restarts.

## Run the CLI

Ingest a folder:

```bash
legal-rag ingest --config ./config/settings.yaml --path ./data/contracts --recursive
```

Query:

```bash
legal-rag query --config ./config/settings.yaml --question "What is the termination notice period?"
```

## Run the React UI

The frontend lives in `frontend/` and talks to the FastAPI API.

```bash
cd /Users/thej/Projects/python-poc/rag_pipeline/frontend
npm install
npm start
```

By default it runs on `http://localhost:3000` and proxies API requests to `http://127.0.0.1:8000`.

If you want to call a different backend URL directly, copy `.env.example` to `.env` and set:

```bash
REACT_APP_API_BASE_URL=http://127.0.0.1:8000
```

Frontend features:

- Multi-file upload to `/v1/ingest/files`
- Chat UI for `/v1/query`
- Inline citation display
- Session memory backed by a generated `session_id`
- New Session button that clears local chat state and backend memory

## Citation Format

The answer prompt labels retrieved evidence blocks as `[C1]`, `[C2]`, and so on. The API and CLI also return structured citation objects containing:

- Source path
- Source type
- Title
- Location info such as page or row range
- Chunk ID

## Operational Notes

- Qdrant runs in local embedded mode by default, so the system works fully offline.
- SQLite FTS5 is used for lexical recall and hybrid retrieval without extra services.
- OCR is optional but strongly recommended for images and scanned PDFs.
- Sentence-transformers models need to be downloaded once before fully offline use unless you already have them cached locally.
- Llama.cpp requires a local GGUF model file. This project intentionally leaves the model artifact outside source control.

## Validation

Lightweight unit tests are in `tests/`. After installing dependencies:

```bash
pytest
```

For a syntax-only smoke check:

```bash
python -m compileall src tests
```
