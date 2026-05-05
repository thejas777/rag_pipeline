from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import List

from ..models import ChunkRecord, RetrievedChunk


def _fts_query(query: str) -> str:
    tokens = re.findall(r"[A-Za-z0-9_]+", query)
    if not tokens:
        return '""'
    return " OR ".join(tokens)


class SQLiteKeywordStore:
    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(str(database_path), check_same_thread=False)
        self.connection.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self.connection.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS chunk_fts USING fts5(
                chunk_id UNINDEXED,
                document_id UNINDEXED,
                source_path UNINDEXED,
                source_type UNINDEXED,
                title UNINDEXED,
                chunk_index UNINDEXED,
                metadata_json UNINDEXED,
                text,
                tokenize = 'porter unicode61'
            )
            """
        )
        self.connection.commit()

    def delete_document(self, document_id: str) -> None:
        self.connection.execute("DELETE FROM chunk_fts WHERE document_id = ?", (document_id,))
        self.connection.commit()

    def upsert(self, chunks: List[ChunkRecord]) -> None:
        rows = [
            (
                chunk.chunk_id,
                chunk.document_id,
                chunk.source_path,
                chunk.source_type,
                chunk.title,
                chunk.chunk_index,
                json.dumps(chunk.metadata),
                chunk.text,
            )
            for chunk in chunks
        ]
        self.connection.executemany(
            """
            INSERT INTO chunk_fts (
                chunk_id, document_id, source_path, source_type, title, chunk_index, metadata_json, text
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        self.connection.commit()

    def search(self, query: str, limit: int) -> List[RetrievedChunk]:
        sql = """
            SELECT
                chunk_id,
                document_id,
                source_path,
                source_type,
                title,
                chunk_index,
                metadata_json,
                text,
                bm25(chunk_fts) AS lexical_score
            FROM chunk_fts
            WHERE chunk_fts MATCH ?
            ORDER BY lexical_score
            LIMIT ?
        """
        rows = self.connection.execute(sql, (_fts_query(query), limit)).fetchall()
        results: List[RetrievedChunk] = []
        for rank, row in enumerate(rows, start=1):
            results.append(
                RetrievedChunk(
                    chunk_id=row["chunk_id"],
                    document_id=row["document_id"],
                    text=row["text"],
                    source_path=row["source_path"],
                    source_type=row["source_type"],
                    title=row["title"],
                    chunk_index=int(row["chunk_index"]),
                    score=1.0 / rank,
                    metadata=json.loads(row["metadata_json"] or "{}"),
                    retrieval_method="keyword",
                )
            )
        return results

    def count(self) -> int:
        row = self.connection.execute("SELECT COUNT(*) AS count FROM chunk_fts").fetchone()
        return int(row["count"])

