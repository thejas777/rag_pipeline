from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


Metadata = Dict[str, Any]


@dataclass
class DocumentSection:
    text: str
    metadata: Metadata = field(default_factory=dict)


@dataclass
class ParsedDocument:
    document_id: str
    source_path: str
    source_type: str
    title: str
    checksum: str
    sections: List[DocumentSection]
    metadata: Metadata = field(default_factory=dict)


@dataclass
class ChunkRecord:
    chunk_id: str
    document_id: str
    text: str
    source_path: str
    source_type: str
    title: str
    chunk_index: int
    retrieval_text: str = ""
    metadata: Metadata = field(default_factory=dict)


@dataclass
class RetrievedChunk:
    chunk_id: str
    document_id: str
    text: str
    source_path: str
    source_type: str
    title: str
    chunk_index: int
    score: float
    metadata: Metadata = field(default_factory=dict)
    retrieval_method: str = "dense"


@dataclass
class Citation:
    citation_id: str
    chunk_id: str
    source_path: str
    source_type: str
    title: str
    locator: str
    excerpt: str


@dataclass
class IngestionReport:
    files_seen: int = 0
    files_indexed: int = 0
    chunks_indexed: int = 0
    skipped: List[str] = field(default_factory=list)


@dataclass
class QueryResult:
    answer: str
    citations: List[Citation]
    retrieved_chunks: List[RetrievedChunk]


@dataclass
class ConversationTurn:
    question: str
    answer: str
