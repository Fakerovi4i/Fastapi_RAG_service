from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph

from app.dto.chunk import ParsedBlock


def _table_to_text(table: Table) -> str:
    rows = []
    for row in table.rows:
        cells = [cell.text.strip() for cell in row.cells]
        rows.append(" | ".join(cells))
    return "\n".join(rows)


def parse_docx(path: str) -> list[ParsedBlock]:
    doc = Document(path)
    blocks: list[ParsedBlock] = []
    section: str | None = None
    parts: list[str] = []

    for item in doc.iter_inner_content():
        if isinstance(item, Paragraph):
            text = item.text.strip()
            if not text:
                continue
            style_name = item.style.name if item.style else ""
            if style_name.startswith("Heading"):
                # начался новый раздел → сохраняем накопленное в старый
                if parts:
                    blocks.append(ParsedBlock(text="\n\n".join(parts), section=section))
                    parts = []
                section = text
            else:
                parts.append(text)
        elif isinstance(item, Table):
            parts.append(_table_to_text(item))

    if parts:
        blocks.append(ParsedBlock(text="\n\n".join(parts), section=section))
    return blocks
