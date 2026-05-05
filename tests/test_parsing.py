from legal_rag.parsing import DocumentParser


def test_structured_text_split_keeps_resume_lines_as_content():
    parser = DocumentParser(enable_ocr=False)
    sections = parser._split_structured_text(
        """SUMMARY
Built systems for analytics.

EXPERIENCE
Senior Engineer at Acme
Worked on search and ranking.

Skills:
Python, FastAPI, RAG
""",
        {"page": 1},
    )

    assert len(sections) == 3
    assert sections[0].metadata["section_title"] == "SUMMARY"
    assert sections[1].metadata["section_title"] == "EXPERIENCE"
    assert "Senior Engineer at Acme" in sections[1].text
    assert sections[2].metadata["section_title"] == "Skills"

