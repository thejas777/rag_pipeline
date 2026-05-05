from __future__ import annotations

import csv
import hashlib
import io
import re
import tempfile
from pathlib import Path
from typing import List, Optional

from .models import DocumentSection, ParsedDocument


class ParserError(RuntimeError):
    pass


class OCREngine:
    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self._rapidocr = None

    def extract_text(self, path: Path) -> str:
        if not self.enabled:
            return ""

        rapid_result = self._extract_with_rapidocr(path)
        if rapid_result is not None:
            return rapid_result

        pytesseract_result = self._extract_with_pytesseract(path)
        if pytesseract_result is not None:
            return pytesseract_result

        raise ParserError(
            "OCR is enabled but no OCR backend is installed. "
            "Install rapidocr-onnxruntime or pytesseract."
        )

    def _extract_with_rapidocr(self, path: Path) -> Optional[str]:
        try:
            from rapidocr_onnxruntime import RapidOCR  # type: ignore
        except ImportError:
            return None

        if self._rapidocr is None:
            self._rapidocr = RapidOCR()
        result, _ = self._rapidocr(str(path))
        if not result:
            return ""
        lines = []
        for item in result:
            if len(item) >= 2:
                lines.append(item[1])
        return "\n".join(lines).strip()

    def _extract_with_pytesseract(self, path: Path) -> Optional[str]:
        try:
            import pytesseract  # type: ignore
        except ImportError:
            return None
        return pytesseract.image_to_string(str(path)).strip()


class DocumentParser:
    TEXT_EXTENSIONS = {".txt", ".md", ".rst"}
    IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tiff", ".bmp"}

    def __init__(self, enable_ocr: bool = True) -> None:
        self.ocr = OCREngine(enabled=enable_ocr)

    def parse(self, path: Path) -> ParsedDocument:
        if not path.exists():
            raise ParserError("Path does not exist: %s" % path)

        suffix = path.suffix.lower()
        checksum = self._checksum(path)
        document_id = hashlib.sha1(f"{path.resolve()}:{checksum}".encode("utf-8")).hexdigest()
        title = path.stem

        if suffix == ".pdf":
            sections = self._parse_pdf(path)
            source_type = "pdf"
        elif suffix in self.TEXT_EXTENSIONS:
            sections = self._parse_text(path)
            source_type = "text"
        elif suffix == ".docx":
            sections = self._parse_docx(path)
            source_type = "docx"
        elif suffix == ".csv":
            sections = self._parse_csv(path)
            source_type = "csv"
        elif suffix in self.IMAGE_EXTENSIONS:
            sections = self._parse_image(path)
            source_type = "image"
        else:
            raise ParserError("Unsupported file extension: %s" % path.suffix)

        return ParsedDocument(
            document_id=document_id,
            source_path=str(path.resolve()),
            source_type=source_type,
            title=title,
            checksum=checksum,
            sections=sections,
            metadata={"source_name": path.name},
        )

    def _parse_text(self, path: Path) -> List[DocumentSection]:
        text = path.read_text(encoding="utf-8", errors="ignore").strip()
        return self._split_structured_text(text, {})

    def _parse_docx(self, path: Path) -> List[DocumentSection]:
        try:
            from docx import Document  # type: ignore
        except ImportError as exc:
            raise ParserError("python-docx is required for DOCX parsing") from exc

        document = Document(str(path))
        sections: List[DocumentSection] = []
        current_heading: Optional[str] = None
        buffer: List[str] = []

        for paragraph in document.paragraphs:
            text = self._clean_line(paragraph.text)
            if not text:
                if buffer and buffer[-1] != "":
                    buffer.append("")
                continue

            style_name = getattr(getattr(paragraph, "style", None), "name", "") or ""
            if style_name.lower().startswith("heading"):
                sections.extend(self._flush_buffer(buffer, {"section_title": current_heading} if current_heading else {}))
                buffer = []
                current_heading = text
                continue

            buffer.append(text)

        sections.extend(self._flush_buffer(buffer, {"section_title": current_heading} if current_heading else {}))
        return sections

    def _parse_csv(self, path: Path) -> List[DocumentSection]:
        sections: List[DocumentSection] = []
        with path.open("r", encoding="utf-8", errors="ignore", newline="") as handle:
            reader = csv.DictReader(handle)
            for row_number, row in enumerate(reader, start=2):
                row_text = " | ".join(f"{key}: {value}" for key, value in row.items())
                row_text = row_text.strip()
                if row_text:
                    sections.append(
                        DocumentSection(
                            text=row_text,
                            metadata={"row_start": row_number, "row_end": row_number},
                        )
                    )
        return sections

    def _parse_image(self, path: Path) -> List[DocumentSection]:
        text = self.ocr.extract_text(path)
        return self._split_structured_text(text, {"page": 1}) if text else []

    def _parse_pdf(self, path: Path) -> List[DocumentSection]:
        try:
            import fitz  # type: ignore
        except ImportError as exc:
            raise ParserError("PyMuPDF is required for PDF parsing") from exc

        sections: List[DocumentSection] = []
        with fitz.open(str(path)) as document:
            for index, page in enumerate(document, start=1):
                text = page.get_text("text").strip()
                if not text:
                    text = self._ocr_pdf_page(page)
                if text:
                    sections.extend(self._split_structured_text(text, {"page": index}))
        return sections

    def _ocr_pdf_page(self, page: object) -> str:
        try:
            pixmap = page.get_pixmap(dpi=200)  # type: ignore[attr-defined]
        except Exception:
            return ""

        with tempfile.NamedTemporaryFile(suffix=".png", delete=True) as handle:
            pixmap.save(handle.name)
            return self.ocr.extract_text(Path(handle.name))

    @staticmethod
    def _checksum(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(io.DEFAULT_BUFFER_SIZE), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def _split_structured_text(self, text: str, base_metadata: dict) -> List[DocumentSection]:
        normalized = text.replace("\r\n", "\n").replace("\r", "\n")
        lines = [self._clean_line(line) for line in normalized.splitlines()]
        sections: List[DocumentSection] = []
        current_heading: Optional[str] = None
        buffer: List[str] = []

        for line in lines:
            if not line:
                if buffer and buffer[-1] != "":
                    buffer.append("")
                continue

            if self._looks_like_heading(line):
                heading_metadata = dict(base_metadata)
                if current_heading:
                    heading_metadata["section_title"] = current_heading
                sections.extend(self._flush_buffer(buffer, heading_metadata))
                buffer = []
                current_heading = self._normalize_heading(line)
                continue

            buffer.append(line)

        tail_metadata = dict(base_metadata)
        if current_heading:
            tail_metadata["section_title"] = current_heading
        sections.extend(self._flush_buffer(buffer, tail_metadata))

        if sections:
            return sections

        fallback = self._clean_text_block(normalized)
        return [DocumentSection(text=fallback, metadata=base_metadata)] if fallback else []

    def _flush_buffer(self, buffer: List[str], metadata: dict) -> List[DocumentSection]:
        text = self._clean_text_block("\n".join(buffer))
        if not text:
            return []
        return [DocumentSection(text=text, metadata=dict(metadata))]

    @staticmethod
    def _clean_line(line: str) -> str:
        compact = re.sub(r"[ \t]+", " ", line).strip()
        compact = compact.replace("\u2022", "- ").replace("•", "- ")
        return compact

    @staticmethod
    def _clean_text_block(text: str) -> str:
        text = re.sub(r"\n[ \t]+", "\n", text)
        text = re.sub(r"[ \t]+\n", "\n", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = re.sub(r"(?<=\w)-\n(?=\w)", "", text)
        return text.strip()

    @staticmethod
    def _normalize_heading(line: str) -> str:
        line = line.lstrip("#").strip()
        return line.rstrip(":").strip()

    @classmethod
    def _looks_like_heading(cls, line: str) -> bool:
        if not line:
            return False
        raw = line.strip()
        if raw.startswith("#"):
            return True
        if len(raw) > 90:
            return False
        if re.match(r"^\d+(\.\d+)*\s+[A-Z][A-Za-z0-9 ,/&()'-]+$", raw):
            return True
        if raw.endswith(":") and len(raw.split()) <= 8:
            return True
        if raw.isupper() and len(raw.split()) <= 10:
            return True
        if raw.endswith((".", "?", "!")):
            return False
        return False
