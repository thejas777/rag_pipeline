from __future__ import annotations

import re
from typing import Iterable, List

from .models import Citation, RetrievedChunk


def format_locator(metadata: dict) -> str:
    if metadata.get("page"):
        return "page %s" % metadata["page"]
    if metadata.get("row_start") and metadata.get("row_end"):
        if metadata["row_start"] == metadata["row_end"]:
            return "row %s" % metadata["row_start"]
        return "rows %s-%s" % (metadata["row_start"], metadata["row_end"])
    if metadata.get("row_start"):
        return "row %s" % metadata["row_start"]
    return "document"


def excerpt_text(text: str, max_chars: int = 220) -> str:
    compact = re.sub(r"\s+", " ", text).strip()
    if len(compact) <= max_chars:
        return compact
    return compact[: max_chars - 3].rstrip() + "..."


def build_citations(chunks: Iterable[RetrievedChunk]) -> List[Citation]:
    citations: List[Citation] = []
    for index, chunk in enumerate(chunks, start=1):
        citations.append(
            Citation(
                citation_id="C%s" % index,
                chunk_id=chunk.chunk_id,
                source_path=chunk.source_path,
                source_type=chunk.source_type,
                title=chunk.title,
                locator=format_locator(chunk.metadata),
                excerpt=excerpt_text(chunk.text),
            )
        )
    return citations


def ensure_inline_citations(answer: str, citations: List[Citation]) -> str:
    if not citations:
        return answer
    if "[C" in answer:
        return answer
    suffix = " ".join("[%s]" % citation.citation_id for citation in citations[:2])
    return "%s\n\nSources: %s" % (answer.strip(), suffix)

