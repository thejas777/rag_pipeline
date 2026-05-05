from __future__ import annotations

import shutil
import uuid
from typing import Annotated, List, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile  # type: ignore
from fastapi.middleware.cors import CORSMiddleware  # type: ignore
from pydantic import BaseModel, Field  # type: ignore

from .service import LegalRAGService


class IngestPathRequest(BaseModel):
    paths: List[str] = Field(default_factory=list)
    recursive: bool = False


class CitationResponse(BaseModel):
    citation_id: str
    chunk_id: str
    source_path: str
    source_type: str
    title: str
    locator: str
    excerpt: str


class QueryRequest(BaseModel):
    question: str
    session_id: Optional[str] = None


class QueryResponse(BaseModel):
    session_id: str
    answer: str
    citations: List[CitationResponse]


class IngestionResponse(BaseModel):
    files_seen: int
    files_indexed: int
    chunks_indexed: int
    skipped: List[str]


def create_app(config_path: Optional[str] = None):
    service = LegalRAGService.from_config(config_path)
    app = FastAPI(title="Legal RAG Pipeline", version="0.1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=service.settings.app.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/v1/stats")
    def stats():
        return service.stats()

    @app.post("/v1/ingest/path", response_model=IngestionResponse)
    def ingest_path(request: IngestPathRequest):
        if not request.paths:
            raise HTTPException(status_code=400, detail="No paths supplied")
        report = service.ingest_paths(request.paths, recursive=request.recursive)
        return report.__dict__

    @app.post("/v1/ingest/files", response_model=IngestionResponse)
    async def ingest_files(files: Annotated[List[UploadFile], File(...)]):
        upload_root = service.settings.resolve_path(service.settings.app.uploads_dir)
        saved_paths: List[str] = []

        for upload in files:
            destination = upload_root / upload.filename
            with destination.open("wb") as handle:
                shutil.copyfileobj(upload.file, handle)
            saved_paths.append(str(destination))

        report = service.ingest_paths(saved_paths, recursive=False)
        return report.__dict__

    @app.post("/v1/query", response_model=QueryResponse)
    def query(request: QueryRequest):
        session_id = request.session_id or str(uuid.uuid4())
        result = service.query(request.question, session_id=session_id)
        return {
            "session_id": session_id,
            "answer": result.answer,
            "citations": [citation.__dict__ for citation in result.citations],
        }

    @app.delete("/v1/sessions/{session_id}")
    def clear_session(session_id: str):
        service.clear_session(session_id)
        return {"session_id": session_id, "cleared": True}

    return app
