from __future__ import annotations

import logging
from pathlib import Path
import threading
from typing import Dict, Iterable, List, Optional

from .chunking import TextChunker
from .citations import build_citations, ensure_inline_citations
from .models import ConversationTurn, IngestionReport, QueryResult, RetrievedChunk
from .parsing import DocumentParser, ParserError
from .providers.embeddings import BaseEmbedder, build_embedder
from .providers.llms import BaseAnswerGenerator, build_answer_generator
from .settings import AppSettings, load_settings
from .store.keyword_store import SQLiteKeywordStore
from .store.qdrant_store import QdrantVectorStore


LOGGER = logging.getLogger("legal_rag")

SYSTEM_PROMPT = """You are a legal retrieval assistant.
Answer the question using only the supplied evidence.
If the evidence is insufficient, say that clearly.
Use inline citations like [C1] or [C2] for every substantive claim.
Do not invent statutes, clauses, or case holdings."""


class LegalRAGService:
    def __init__(self, settings: AppSettings) -> None:
        self.settings = settings
        logging.basicConfig(level=getattr(logging, settings.app.log_level.upper(), logging.INFO))
        self.parser = DocumentParser(enable_ocr=settings.ingestion.enable_ocr)
        self.chunker = TextChunker(
            chunk_size_chars=settings.chunking.chunk_size_chars,
            chunk_overlap_chars=settings.chunking.chunk_overlap_chars,
            min_chunk_chars=settings.chunking.min_chunk_chars,
        )
        self._embedder: Optional[BaseEmbedder] = None
        self._generator: Optional[BaseAnswerGenerator] = None
        self.vector_store = QdrantVectorStore(settings)
        self.keyword_store = SQLiteKeywordStore(settings.resolve_path(settings.storage.keyword_index_path))
        self._session_lock = threading.Lock()
        self._session_memory: Dict[str, List[ConversationTurn]] = {}

    @classmethod
    def from_config(cls, config_path: Optional[str] = None) -> "LegalRAGService":
        return cls(load_settings(config_path))

    @property
    def embedder(self) -> BaseEmbedder:
        if self._embedder is None:
            self._embedder = build_embedder(self.settings)
        return self._embedder

    @property
    def generator(self) -> BaseAnswerGenerator:
        if self._generator is None:
            self._generator = build_answer_generator(self.settings)
        return self._generator

    def ingest_paths(self, paths: Iterable[str], recursive: bool = False) -> IngestionReport:
        report = IngestionReport()
        expanded_paths = self._expand_paths(paths, recursive=recursive)
        report.files_seen = len(expanded_paths)

        for path in expanded_paths:
            try:
                parsed_document = self.parser.parse(path)
                chunks = self.chunker.chunk_document(parsed_document)
                if not chunks:
                    report.skipped.append("%s: no readable text found" % path)
                    continue

                embeddings = self.embedder.embed_texts(
                    [chunk.retrieval_text or chunk.text for chunk in chunks]
                )
                vector_size = len(embeddings[0])
                self.vector_store.ensure_collection(vector_size)
                self.vector_store.delete_document(parsed_document.document_id)
                self.keyword_store.delete_document(parsed_document.document_id)
                self.vector_store.upsert(chunks, embeddings)
                self.keyword_store.upsert(chunks)

                report.files_indexed += 1
                report.chunks_indexed += len(chunks)
                LOGGER.info("Indexed %s with %s chunks", path, len(chunks))
            except ParserError as exc:
                report.skipped.append("%s: %s" % (path, exc))
            except Exception as exc:  # pragma: no cover - operational safety
                report.skipped.append("%s: %s" % (path, exc))
        return report

    def query(self, question: str, session_id: Optional[str] = None) -> QueryResult:
        dense_hits = self.vector_store.search(
            self.embedder.embed_query(question),
            limit=self.settings.retrieval.dense_top_k,
        )
        keyword_hits = self.keyword_store.search(
            question,
            limit=self.settings.retrieval.keyword_top_k,
        )
        fused = reciprocal_rank_fusion(
            [dense_hits, keyword_hits],
            rrf_k=self.settings.retrieval.rrf_k,
            final_top_k=self.settings.retrieval.final_top_k,
        )
        if not fused:
            return QueryResult(
                answer="I could not find enough indexed context to answer that question.",
                citations=[],
                retrieved_chunks=[],
            )

        selected = fused[: self.settings.retrieval.max_context_chunks]
        citations = build_citations(selected)
        history = self.get_session_history(session_id)
        answer = self.generator.generate(
            SYSTEM_PROMPT,
            self._build_user_prompt(question, selected, citations, history),
        )
        if session_id:
            self.append_session_turn(session_id, question, answer)
        return QueryResult(
            answer=ensure_inline_citations(answer, citations),
            citations=citations,
            retrieved_chunks=selected,
        )

    def stats(self) -> Dict[str, int]:
        return {
            "vector_chunks": self.vector_store.count(),
            "keyword_chunks": self.keyword_store.count(),
            "active_sessions": len(self._session_memory),
        }

    def clear_session(self, session_id: str) -> None:
        with self._session_lock:
            self._session_memory.pop(session_id, None)

    def get_session_history(self, session_id: Optional[str]) -> List[ConversationTurn]:
        if not session_id:
            return []
        with self._session_lock:
            return list(self._session_memory.get(session_id, []))

    def append_session_turn(self, session_id: str, question: str, answer: str) -> None:
        limit = max(1, self.settings.app.session_history_turns)
        with self._session_lock:
            history = self._session_memory.setdefault(session_id, [])
            history.append(ConversationTurn(question=question, answer=answer))
            if len(history) > limit:
                del history[:-limit]

    def _expand_paths(self, raw_paths: Iterable[str], recursive: bool) -> List[Path]:
        supported = {ext.lower() for ext in self.settings.ingestion.supported_extensions}
        expanded: List[Path] = []
        for raw_path in raw_paths:
            path = Path(raw_path).expanduser()
            if not path.is_absolute():
                path = (Path.cwd() / path).resolve()
            if path.is_file() and path.suffix.lower() in supported:
                expanded.append(path)
            elif path.is_dir():
                pattern = "**/*" if recursive else "*"
                for candidate in sorted(path.glob(pattern)):
                    if candidate.is_file() and candidate.suffix.lower() in supported:
                        expanded.append(candidate.resolve())
        return expanded

    @staticmethod
    def _build_user_prompt(
        question: str,
        chunks: List[RetrievedChunk],
        citations: List[object],
        history: List[ConversationTurn],
    ) -> str:
        evidence_blocks = []
        for citation, chunk in zip(citations, chunks):
            evidence_blocks.append(
                "[{cid}] {source} | {locator}\n{body}".format(
                    cid=citation.citation_id,
                    source=chunk.source_path,
                    locator=citation.locator,
                    body=chunk.text,
                )
            )
        history_block = "No prior conversation."
        if history:
            history_block = "\n\n".join(
                "User: {question}\nAssistant: {answer}".format(
                    question=turn.question,
                    answer=turn.answer,
                )
                for turn in history
            )
        return (
            "Conversation so far:\n{history}\n\nQuestion:\n{question}\n\nEvidence:\n{evidence}\n\n"
            "Write a concise answer supported by the evidence only."
        ).format(
            history=history_block,
            question=question,
            evidence="\n\n".join(evidence_blocks),
        )


def reciprocal_rank_fusion(
    result_sets: List[List[RetrievedChunk]],
    rrf_k: int,
    final_top_k: int,
) -> List[RetrievedChunk]:
    scores: Dict[str, float] = {}
    winner: Dict[str, RetrievedChunk] = {}
    for result_set in result_sets:
        for rank, item in enumerate(result_set, start=1):
            scores[item.chunk_id] = scores.get(item.chunk_id, 0.0) + 1.0 / (rrf_k + rank)
            if item.chunk_id not in winner:
                winner[item.chunk_id] = item

    ordered = sorted(scores.items(), key=lambda pair: pair[1], reverse=True)[:final_top_k]
    fused: List[RetrievedChunk] = []
    for chunk_id, score in ordered:
        item = winner[chunk_id]
        item.score = score
        fused.append(item)
    return fused
