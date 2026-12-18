from app.chunking.chunker import Chunker
from app.dto.chunk import ParsedBlock


def test_short_block_stays_one_chunk():
    chunks = Chunker().split([ParsedBlock(text="Hello world", page=1)])
    assert len(chunks) == 1
    assert chunks[0].text == "Hello world"


def test_long_block_is_split():
    text = "\n\n".join(["word " * 30] * 5)
    chunks = Chunker(chunk_size=200, overlap=20).split([ParsedBlock(text=text)])
    assert len(chunks) > 1


def test_section_added_and_page_kept():
    block = ParsedBlock(text="Body", page=3, section="Pricing")
    [chunk] = Chunker().split([block])
    assert chunk.text.startswith("Pricing\n")
    assert chunk.page == 3
    assert chunk.section == "Pricing"
