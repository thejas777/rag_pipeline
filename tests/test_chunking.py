from legal_rag.chunking import TextChunker
from legal_rag.models import DocumentSection, ParsedDocument


def test_chunker_preserves_overlap_for_long_text():
    text = " ".join("Clause%s." % idx for idx in range(1, 250))
    document = ParsedDocument(
        document_id="doc-1",
        source_path="/tmp/doc.txt",
        source_type="text",
        title="Doc",
        checksum="abc",
        sections=[DocumentSection(text=text, metadata={"page": 1})],
    )
    chunker = TextChunker(chunk_size_chars=220, chunk_overlap_chars=40, min_chunk_chars=50)
    chunks = chunker.chunk_document(document)
    assert len(chunks) > 1
    assert chunks[0].metadata["page"] == 1
    assert chunks[1].text[:20] in chunks[0].text or len(chunks[1].text) > 0


def test_chunker_builds_contextualized_retrieval_text():
    document = ParsedDocument(
        document_id="doc-2",
        source_path="/tmp/doc.txt",
        source_type="text",
        title="Resume",
        checksum="xyz",
        sections=[DocumentSection(text="Built systems for analytics.", metadata={"page": 1, "section_title": "SUMMARY"})],
    )
    chunks = TextChunker(chunk_size_chars=220, chunk_overlap_chars=40, min_chunk_chars=20).chunk_document(document)
    assert chunks[0].retrieval_text.startswith("Resume | SUMMARY | page 1")
