from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Iterable, List

from .models import ChunkRecord, DocumentSection, ParsedDocument


def _normalize_text(text: str) -> str:
    return re.sub(r"\n{3,}", "\n\n", text.replace("\r\n", "\n").replace("\r", "\n")).strip()


def _build_context_prefix(document: ParsedDocument, metadata: dict) -> str:
    parts = [document.title]
    section_title = metadata.get("section_title")
    if section_title:
        parts.append(str(section_title))
    if metadata.get("page"):
        parts.append("page %s" % metadata["page"])
    if metadata.get("row_start"):
        parts.append("row %s" % metadata["row_start"])
    return " | ".join(part.strip() for part in parts if str(part).strip())


def _sentence_units(text: str) -> List[str]:
    text = _normalize_text(text)
    if not text:
        return []
    paragraphs = [part.strip() for part in re.split(r"\n{2,}", text) if part.strip()]
    if not paragraphs:
        return [text]

    units: List[str] = []
    for paragraph in paragraphs:
        fragments = re.split(r"(?<=[.!?])\s+", paragraph)
        for fragment in fragments:
            cleaned = fragment.strip()
            if cleaned:
                units.append(cleaned)
    return units or [text]


@dataclass
class TextChunker:
    chunk_size_chars: int = 1600
    chunk_overlap_chars: int = 250
    min_chunk_chars: int = 120

    def chunk_document(self, document: ParsedDocument) -> List[ChunkRecord]:
        chunks: List[ChunkRecord] = []
        chunk_index = 0

        for section in document.sections:
            for piece in self._chunk_section(section):
                chunk_id = hashlib.sha1(
                    f"{document.document_id}:{chunk_index}:{piece}".encode("utf-8")
                ).hexdigest()
                metadata = dict(document.metadata)
                metadata.update(section.metadata)
                chunks.append(
                    ChunkRecord(
                        chunk_id=chunk_id,
                        document_id=document.document_id,
                        text=piece,
                        retrieval_text=self._build_retrieval_text(document, metadata, piece),
                        source_path=document.source_path,
                        source_type=document.source_type,
                        title=document.title,
                        chunk_index=chunk_index,
                        metadata=metadata,
                    )
                )
                chunk_index += 1
        return chunks

    def _chunk_section(self, section: DocumentSection) -> Iterable[str]:
        units = _sentence_units(section.text)
        if not units:
            return []

        chunks: List[str] = []
        current = ""
        for unit in units:
            addition = unit if not current else current + " " + unit
            if len(addition) <= self.chunk_size_chars:
                current = addition
                continue

            if current:
                chunks.append(current.strip())
            overlap = current[-self.chunk_overlap_chars :].strip() if current else ""
            current = (overlap + " " + unit).strip() if overlap else unit

            while len(current) > self.chunk_size_chars:
                head = current[: self.chunk_size_chars].strip()
                chunks.append(head)
                current = current[max(0, self.chunk_size_chars - self.chunk_overlap_chars) :].strip()

        if current:
            chunks.append(current.strip())

        return [chunk for chunk in chunks if len(chunk) >= self.min_chunk_chars or len(chunks) == 1]

    @staticmethod
    def _build_retrieval_text(document: ParsedDocument, metadata: dict, piece: str) -> str:
        prefix = _build_context_prefix(document, metadata)
        if not prefix:
            return piece
        return "%s\n%s" % (prefix, piece)
