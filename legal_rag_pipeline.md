# Legal RAG Pipeline Analysis And Production Design

## What The Original Note Covered

The original draft captured the right high-level RAG flow:

Upload -> Chunk -> Embed -> Store -> Retrieve -> Answer with citations

That is a good starting point, but it was still a prototype sketch. It assumed:

- OpenAI-only embeddings
- PDF and text as the main source types
- A single vector retrieval path
- No concrete production package structure
- No offline strategy for local models
- No OCR path for images and scanned PDFs
- No operational guidance for ingestion, indexing, and hybrid search

## What A Production-Ready Version Needs

To meet your requirements, the pipeline has to support both local and cloud execution while keeping the application shape identical. That means the main runtime should swap providers through configuration instead of branching into two different codebases.

### Required capabilities

1. Multi-format ingestion

- PDF
- TXT and Markdown
- DOCX
- CSV
- Image files

2. Grounded answers

- Inline citations such as `[C1]`
- Structured citation payload in API responses
- Metadata-aware locators such as `page 4` or `row 18`

3. Offline + online modes

- Offline: local embeddings + local LLM + local Qdrant
- Online: OpenAI embeddings + OpenAI generation + Qdrant local or remote

4. Production shape

- Config-driven providers
- Clear package boundaries
- Incremental ingestion with document replacement
- Hybrid retrieval, not semantic retrieval alone
- API + CLI, not notebook-only code
- Explicit setup and runtime documentation

## Architecture Chosen For This Folder

```text
Files
  -> parser registry
  -> OCR fallback
  -> section-aware chunking
  -> embeddings provider
  -> Qdrant vector index
  -> SQLite FTS5 keyword index
  -> reciprocal-rank fusion
  -> LLM answer generation
  -> answer + citations
```

### Why this architecture

- Qdrant local mode keeps the system usable fully offline.
- SQLite FTS5 adds keyword recall without introducing another service.
- Provider abstraction lets you switch between local models and OpenAI using config.
- OCR support makes image and scanned-document ingestion practical.
- Chunk metadata is preserved so citations can point to page or row locations.

## Implemented Stack In `rag_pipeline`

### Storage

- Dense retrieval: Qdrant
- Keyword retrieval: SQLite FTS5

### Parsing

- PDF: PyMuPDF
- DOCX: python-docx
- CSV: Python csv reader
- Images: OCR via RapidOCR or pytesseract

### Model providers

- Local embeddings: sentence-transformers
- Local LLM: llama.cpp with a GGUF llama model
- OpenAI embeddings: `text-embedding-3-small`
- OpenAI generation: `gpt-4.1-mini`

## What Was Added

This folder now includes:

- A standalone Python package under `src/legal_rag/`
- YAML configuration for provider switching
- FastAPI application
- CLI for ingest/query/serve/stats
- Hybrid retrieval with citation-aware prompting
- Tests for chunking, citations, and settings behavior
- A new `README.md` with setup and runtime instructions

## Recommended Next Enhancements

These are good phase-2 upgrades after the current production baseline:

- Cross-encoder re-ranking for legal relevance
- Access control and tenant separation
- Background ingestion jobs and queueing
- Document versioning and audit logs
- Structured response mode for downstream workflows
- Evaluation set with retrieval and grounded-answer scoring

## Summary

The original markdown described a valid mini RAG idea. The implementation in this folder upgrades it into a configurable production-style pipeline that supports:

- multiple document types
- local and OpenAI model providers
- offline and online operation
- hybrid retrieval
- answer citations
