"""Legal RAG pipeline package."""

from .service import LegalRAGService
from .settings import AppSettings, load_settings

__all__ = ["AppSettings", "LegalRAGService", "load_settings"]

