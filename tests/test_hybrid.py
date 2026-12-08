from app.dto.chunk import FoundChunk
from app.services.hybrid_search import rrf_merge


def chunk(chunk_id: int) -> FoundChunk:
    return FoundChunk(
        chunk_id=chunk_id,
        document_id=1,
        filename="a.pdf",
        company="X",
        page=None,
        section=None,
        text=str(chunk_id),
        score=0.0,
    )


def test_rrf_prefers_chunk_found_by_both():
    vector = [chunk(1), chunk(2), chunk(3)]
    fulltext = [chunk(3), chunk(4)]
    merged = rrf_merge([vector, fulltext])
    assert merged[0].chunk_id == 3  # 3-й в векторах + 1-й в тексте
    assert {c.chunk_id for c in merged} == {1, 2, 3, 4}  # без дублей
