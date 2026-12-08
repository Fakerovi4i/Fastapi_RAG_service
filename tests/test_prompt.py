from app.dto.chunk import FoundChunk
from app.services.ask import build_messages


def make_chunk(text: str, page: int = 1) -> FoundChunk:
    return FoundChunk(
        document_id=1,
        filename="a.pdf",
        company="ACME",
        page=page,
        section=None,
        text=text,
        score=0.9,
        chunk_id=1,
    )


def test_sources_are_numbered_from_one():
    messages = build_messages("Q?", [make_chunk("first"), make_chunk("second")])
    user = messages[1]["content"]
    assert "[1]" in user and "first" in user
    assert "[2]" in user and "second" in user
    assert "Q?" in user
