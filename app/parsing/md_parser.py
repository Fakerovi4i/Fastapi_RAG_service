import re

from app.dto.chunk import ParsedBlock

_HEADING = re.compile(r"^#{1,6}\s+(.+)$")
_MANY_BLANK = re.compile(r"\n{3,}")
_EMPHASIS = re.compile(r"\*{1,3}([^*\n]+?)\*{1,3}")  # **жирный**, *курсив*
_RULE = re.compile(r"^[ \t|:\-]*-[ \t|:\-]*(?:\n|$)", re.MULTILINE)  # |---|---| и ---
_SPACES = re.compile(r"[ \t]{2,}")
_LINK = re.compile(r"\[([^\]]+)\]\([^)]+\)")


def _clean_md(text: str) -> str:
    text = _LINK.sub(r"\1", text)
    text = _EMPHASIS.sub(r"\1", text)
    text = _RULE.sub("", text)
    text = _SPACES.sub(" ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    text = _MANY_BLANK.sub("\n\n", text)
    return text.strip()


def _make_block(lines: list[str], section: str | None) -> ParsedBlock | None:
    text = _clean_md("\n".join(lines))
    return ParsedBlock(text=text, section=section) if text else None


def parse_md(path: str) -> list[ParsedBlock]:
    with open(path, encoding="utf-8") as f:
        lines = f.read().splitlines()

    blocks: list[ParsedBlock] = []
    section: str | None = None
    buffer: list[str] = []

    for line in lines:
        match = _HEADING.match(line)
        if match:
            if block := _make_block(buffer, section):
                blocks.append(block)
            buffer = []
            section = match.group(1).strip()
        else:
            buffer.append(line)

    if block := _make_block(buffer, section):
        blocks.append(block)

    return blocks
