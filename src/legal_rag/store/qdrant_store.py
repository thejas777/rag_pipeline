from __future__ import annotations

import uuid
from typing import List

from ..models import ChunkRecord, RetrievedChunk
from ..settings import AppSettings


class QdrantVectorStore:
    def __init__(self, settings: AppSettings) -> None:
        try:
            from qdrant_client import QdrantClient  # type: ignore
            from qdrant_client.http import models  # type: ignore
        except ImportError as exc:
            raise RuntimeError("qdrant-client is required for vector storage") from exc

        self._models = models
        storage = settings.storage
        if storage.qdrant_mode == "remote":
            if not storage.qdrant_url:
                raise RuntimeError("storage.qdrant_url is required when qdrant_mode=remote")
            self.client = QdrantClient(url=storage.qdrant_url, api_key=storage.qdrant_api_key)
        else:
            self.client = QdrantClient(path=str(settings.resolve_path(storage.qdrant_path)))
        self.collection_name = storage.collection_name

    def ensure_collection(self, vector_size: int) -> None:
        models = self._models
        if self.client.collection_exists(self.collection_name):
            return
        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=models.VectorParams(size=vector_size, distance=models.Distance.COSINE),
        )

    def delete_document(self, document_id: str) -> None:
        if not self.client.collection_exists(self.collection_name):
            return
        models = self._models
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="document_id",
                            match=models.MatchValue(value=document_id),
                        )
                    ]
                )
            ),
        )

    def upsert(self, chunks: List[ChunkRecord], embeddings: List[List[float]]) -> None:
        models = self._models
        points = []
        for chunk, vector in zip(chunks, embeddings):
            payload = {
                "chunk_id": chunk.chunk_id,
                "document_id": chunk.document_id,
                "source_path": chunk.source_path,
                "source_type": chunk.source_type,
                "title": chunk.title,
                "chunk_index": chunk.chunk_index,
                "text": chunk.text,
                "metadata": chunk.metadata,
            }
            points.append(
                models.PointStruct(
                    id=str(uuid.uuid5(uuid.NAMESPACE_URL, chunk.chunk_id)),
                    vector=vector,
                    payload=payload,
                )
            )
        self.client.upsert(collection_name=self.collection_name, points=points)

    def search(self, query_vector: List[float], limit: int) -> List[RetrievedChunk]:
        if not self.client.collection_exists(self.collection_name):
            return []
        if hasattr(self.client, "search"):
            hits = self.client.search(
                collection_name=self.collection_name,
                query_vector=query_vector,
                limit=limit,
                with_payload=True,
            )
        else:
            response = self.client.query_points(
                collection_name=self.collection_name,
                query=query_vector,
                limit=limit,
                with_payload=True,
            )
            hits = getattr(response, "points", response)
        results: List[RetrievedChunk] = []
        for hit in hits:
            payload = hit.payload or {}
            results.append(
                RetrievedChunk(
                    chunk_id=payload.get("chunk_id", str(hit.id)),
                    document_id=payload.get("document_id", ""),
                    text=payload.get("text", ""),
                    source_path=payload.get("source_path", ""),
                    source_type=payload.get("source_type", ""),
                    title=payload.get("title", ""),
                    chunk_index=payload.get("chunk_index", 0),
                    score=float(hit.score),
                    metadata=payload.get("metadata", {}),
                    retrieval_method="dense",
                )
            )
        return results

    def count(self) -> int:
        if not self.client.collection_exists(self.collection_name):
            return 0
        return self.client.count(collection_name=self.collection_name, exact=True).count
