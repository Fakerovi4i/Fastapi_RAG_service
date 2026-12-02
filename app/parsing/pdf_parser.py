import re
import unicodedata
from collections import Counter
from collections.abc import Iterator

import pymupdf

from app.dto.chunk import ParsedBlock

HEADING_DELTA = 1.0                                   # на сколько pt заголовок крупнее текста

_HYPHEN_WRAP = re.compile(r"(\w)-\n(\w)")             # "alterna-\ntive" → "alternative"
_LINE_WRAP = re.compile(r"\n(?!\s*(?:[•\-*]|\d+[.)])\s)")
_SPACES = re.compile(r"[ \t]+")

Line = tuple[str, float]                              # (текст строки, размер шрифта)


def _clean_block(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = _HYPHEN_WRAP.sub(r"\1\2", text)            # сначала склеиваем переносы с дефисом
    text = _LINE_WRAP.sub(" ", text)
    text = _SPACES.sub(" ", text)
    return text.strip()


def _text_blocks(page: pymupdf.Page) -> Iterator[list[Line]]:
    """Текстовые блоки страницы; каждый блок — список строк с размером шрифта."""
    for block in page.get_text("dict")["blocks"]:
        if block["type"] != 0:                        # пропускаем картинки
            continue
        lines: list[Line] = []
        for line in block["lines"]:
            if not line["spans"]:
                continue
            text = "".join(span["text"] for span in line["spans"])
            size = max(span["size"] for span in line["spans"])
            lines.append((text, size))
        if lines:
            yield lines


def _body_font_size(doc: pymupdf.Document) -> float:
    """Основной размер шрифта: каким набрано больше всего символов."""
    chars_by_size: Counter[float] = Counter()
    for page in doc:
        for lines in _text_blocks(page):
            for text, size in lines:
                chars_by_size[round(size)] += len(text)
    return chars_by_size.most_common(1)[0][0] if chars_by_size else 0.0


def parse_pdf(path: str) -> list[ParsedBlock]:
    blocks: list[ParsedBlock] = []
    with pymupdf.open(path) as doc:
        threshold = _body_font_size(doc) + HEADING_DELTA
        section: str | None = None                    # раздел может продолжаться на след. странице

        for page_number, page in enumerate(doc, start=1):
            paragraphs: list[str] = []
            for lines in _text_blocks(page):
                text = _clean_block("\n".join(t for t, _ in lines))
                if not text:
                    continue
                if all(size >= threshold for _, size in lines):   # весь блок крупный → заголовок
                    if paragraphs:                    # закрываем предыдущий раздел
                        blocks.append(ParsedBlock("\n\n".join(paragraphs), page_number, section))
                        paragraphs = []
                    section = text
                else:
                    paragraphs.append(text)

            if paragraphs:                            # конец страницы
                blocks.append(ParsedBlock("\n\n".join(paragraphs), page_number, section))

    return blocks
