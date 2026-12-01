import pymupdf
import re

from app.dto.chunk import ParsedBlock

# \n, после которого НЕ идёт маркер списка (•, -, *, 1. или 1))
_LINE_WRAP = re.compile(r"\n(?!\s*(?:[•\-*]|\d+[.)])\s)")
_SPACES = re.compile(r"[ \t]+")

def _clean_block(text: str) -> str:
    text = _LINE_WRAP.sub(" ", text)
    text = _SPACES.sub(" ", text)
    return text.strip()

def parse_pdf(path: str) -> list[ParsedBlock]:
    blocks: list[ParsedBlock] = []
    with pymupdf.open(path) as doc:
        for page_number, page in enumerate(doc, start=1):
            paragraphs = [
                _clean_block(b[4])
                for b in page.get_text("blocks")
                if b[6] == 0 and b[4].strip()   # 0 = текстовый блок, не картинка
            ]
            if paragraphs:
                blocks.append(ParsedBlock(text="\n\n".join(paragraphs), page=page_number))
    return blocks
