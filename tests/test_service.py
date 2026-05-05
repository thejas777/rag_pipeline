from legal_rag.citations import build_citations
from legal_rag.models import ConversationTurn, RetrievedChunk
from legal_rag.service import LegalRAGService


def test_build_user_prompt_includes_history_and_evidence():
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
    prompt = LegalRAGService._build_user_prompt(
        question="What is the notice period?",
        chunks=[chunk],
        citations=citations,
        history=[ConversationTurn(question="What document is this?", answer="It is an employment agreement.")],
    )
    assert "Conversation so far" in prompt
    assert "What document is this?" in prompt
    assert "[C1]" in prompt
    assert "Termination requires thirty days written notice." in prompt

