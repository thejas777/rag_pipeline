from __future__ import annotations

import os
from abc import ABC, abstractmethod
from typing import List, Optional

from ..settings import AppSettings


class BaseEmbedder(ABC):
    @abstractmethod
    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        raise NotImplementedError

    @abstractmethod
    def embed_query(self, query: str) -> List[float]:
        raise NotImplementedError


class LocalSentenceTransformerEmbedder(BaseEmbedder):
    def __init__(self, model_name: str, device: str, batch_size: int, normalize: bool) -> None:
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is required for local embeddings. "
                "Install with: pip install -e '.[local]'"
            ) from exc

        self._model = SentenceTransformer(model_name, device=device)
        self.batch_size = batch_size
        self.normalize = normalize

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        matrix = self._model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return matrix.tolist()

    def embed_query(self, query: str) -> List[float]:
        return self.embed_texts([query])[0]


class OpenAIEmbedder(BaseEmbedder):
    def __init__(self, model: str, dimensions: Optional[int] = None) -> None:
        try:
            from openai import OpenAI  # type: ignore
        except ImportError as exc:
            raise RuntimeError("openai package is required for OpenAI embeddings") from exc

        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.model = model
        self.dimensions = dimensions

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        payload = {"model": self.model, "input": texts}
        if self.dimensions:
            payload["dimensions"] = self.dimensions
        response = self.client.embeddings.create(**payload)
        return [item.embedding for item in response.data]

    def embed_query(self, query: str) -> List[float]:
        return self.embed_texts([query])[0]


def build_embedder(settings: AppSettings) -> BaseEmbedder:
    provider = settings.embeddings.provider.lower()
    if provider == "local":
        return LocalSentenceTransformerEmbedder(
            model_name=settings.embeddings.local_model_name,
            device=settings.embeddings.local_device,
            batch_size=settings.embeddings.batch_size,
            normalize=settings.embeddings.normalize,
        )
    if provider == "openai":
        return OpenAIEmbedder(
            model=settings.embeddings.openai_model,
            dimensions=settings.embeddings.openai_dimensions,
        )
    raise ValueError("Unsupported embeddings provider: %s" % settings.embeddings.provider)

