from collections.abc import Callable
from pathlib import Path

from app.dto.chunk import ParsedBlock
from app.parsing.docx_parser import parse_docx
from app.parsing.md_parser import parse_md
from app.parsing.pdf_parser import parse_pdf

PARSERS: dict[str, Callable[[str], list[ParsedBlock]]] = {
    ".pdf": parse_pdf,
    ".docx": parse_docx,
    ".md": parse_md,
}


def parse_file(path: str) -> list[ParsedBlock]:
    extension = Path(path).suffix.lower()
    parser = PARSERS.get(extension)
    if parser is None:
        raise ValueError(f"No parser for {extension}")
    return parser(path)
