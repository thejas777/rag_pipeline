from legal_rag.citations import build_citations, ensure_inline_citations, format_locator
from legal_rag.models import RetrievedChunk


def test_locator_formats_page_and_row():
    assert format_locator({"page": 3}) == "page 3"
    assert format_locator({"row_start": 7, "row_end": 7}) == "row 7"


def test_citations_and_inline_fallback():
    chunk = RetrievedChunk(
        chunk_id="chunk-1",
        document_id="doc-1",
        text="Termination requires thirty days written notice.",
        source_path="/tmp/sample.pdf",
        source_type="pdf",
        title="sample",
        chunk_index=0,
        score=1.0,
        metadata={"page": 2},
    )
    citations = build_citations([chunk])
    assert citations[0].citation_id == "C1"
    answer = ensure_inline_citations("The agreement needs notice.", citations)
    assert "[C1]" in answer

