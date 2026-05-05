from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


def _parse_env_value(raw: str) -> Any:
    lowered = raw.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    if lowered in {"none", "null"}:
        return None
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        pass
    if raw.startswith("[") or raw.startswith("{"):
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return raw
    return raw


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _apply_env_overrides(data: Dict[str, Any], prefix: str = "LEGAL_RAG__") -> Dict[str, Any]:
    result = dict(data)
    for env_key, raw_value in os.environ.items():
        if not env_key.startswith(prefix):
            continue
        path_parts = env_key[len(prefix) :].lower().split("__")
        cursor = result
        for part in path_parts[:-1]:
            cursor = cursor.setdefault(part, {})
        cursor[path_parts[-1]] = _parse_env_value(raw_value)
    return result


@dataclass
class AppRuntimeSettings:
    base_dir: str = "."
    data_dir: str = "./data"
    uploads_dir: str = "./data/uploads"
    log_level: str = "INFO"
    cors_origins: List[str] = field(
        default_factory=lambda: [
            "http://localhost:3000",
            "http://127.0.0.1:3000",
        ]
    )
    session_history_turns: int = 6


@dataclass
class StorageSettings:
    collection_name: str = "legal_rag_chunks"
    qdrant_mode: str = "local"
    qdrant_path: str = "./data/qdrant"
    qdrant_url: Optional[str] = None
    qdrant_api_key: Optional[str] = None
    keyword_index_path: str = "./data/keyword_index.sqlite3"


@dataclass
class ChunkingSettings:
    chunk_size_chars: int = 1600
    chunk_overlap_chars: int = 250
    min_chunk_chars: int = 120


@dataclass
class RetrievalSettings:
    dense_top_k: int = 12
    keyword_top_k: int = 12
    final_top_k: int = 6
    max_context_chunks: int = 6
    rrf_k: int = 60


@dataclass
class IngestionSettings:
    enable_ocr: bool = True
    supported_extensions: List[str] = field(
        default_factory=lambda: [
            ".pdf",
            ".txt",
            ".md",
            ".docx",
            ".csv",
            ".png",
            ".jpg",
            ".jpeg",
            ".tiff",
            ".bmp",
        ]
    )


@dataclass
class EmbeddingSettings:
    provider: str = "local"
    local_model_name: str = "BAAI/bge-small-en-v1.5"
    local_device: str = "cpu"
    batch_size: int = 8
    normalize: bool = True
    openai_model: str = "text-embedding-3-small"
    openai_dimensions: Optional[int] = None


@dataclass
class LLMSettings:
    provider: str = "local"
    local_model_path: str = "./models/gemma-3-4b-it-q4_0.gguf"
    local_chat_format: str = "gemma"
    local_n_ctx: int = 2048
    local_n_gpu_layers: int = 0
    temperature: float = 0.1
    max_output_tokens: int = 400
    openai_model: str = "gpt-4.1-mini"


@dataclass
class AppSettings:
    app: AppRuntimeSettings = field(default_factory=AppRuntimeSettings)
    storage: StorageSettings = field(default_factory=StorageSettings)
    chunking: ChunkingSettings = field(default_factory=ChunkingSettings)
    retrieval: RetrievalSettings = field(default_factory=RetrievalSettings)
    ingestion: IngestionSettings = field(default_factory=IngestionSettings)
    embeddings: EmbeddingSettings = field(default_factory=EmbeddingSettings)
    llm: LLMSettings = field(default_factory=LLMSettings)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AppSettings":
        return cls(
            app=AppRuntimeSettings(**data.get("app", {})),
            storage=StorageSettings(**data.get("storage", {})),
            chunking=ChunkingSettings(**data.get("chunking", {})),
            retrieval=RetrievalSettings(**data.get("retrieval", {})),
            ingestion=IngestionSettings(**data.get("ingestion", {})),
            embeddings=EmbeddingSettings(**data.get("embeddings", {})),
            llm=LLMSettings(**data.get("llm", {})),
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @property
    def base_dir(self) -> Path:
        return Path(self.app.base_dir).resolve()

    def resolve_path(self, raw_path: str) -> Path:
        path = Path(raw_path)
        return path if path.is_absolute() else (self.base_dir / path).resolve()

    def ensure_runtime_dirs(self) -> None:
        self.resolve_path(self.app.data_dir).mkdir(parents=True, exist_ok=True)
        self.resolve_path(self.app.uploads_dir).mkdir(parents=True, exist_ok=True)
        if self.storage.qdrant_mode == "local":
            self.resolve_path(self.storage.qdrant_path).mkdir(parents=True, exist_ok=True)
        self.resolve_path(self.storage.keyword_index_path).parent.mkdir(parents=True, exist_ok=True)


def load_settings(config_path: Optional[str] = None) -> AppSettings:
    explicit = config_path or os.getenv("LEGAL_RAG_CONFIG")
    loaded: Dict[str, Any] = {}
    base_dir = Path.cwd()

    if explicit:
        resolved = Path(explicit).expanduser().resolve()
        if resolved.exists():
            with resolved.open("r", encoding="utf-8") as handle:
                loaded = yaml.safe_load(handle) or {}
            base_dir = resolved.parent.parent if resolved.parent.name == "config" else resolved.parent
    loaded = _apply_env_overrides(loaded)
    loaded.setdefault("app", {})
    loaded["app"].setdefault("base_dir", str(base_dir))
    settings = AppSettings.from_dict(loaded)
    settings.ensure_runtime_dirs()
    return settings
