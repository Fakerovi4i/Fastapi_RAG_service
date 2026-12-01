from app.dto.chunk import ParsedBlock

CHUNK_SIZE = 1500
CHUNK_OVERLAP = 150
SEPARATORS = ["\n\n", "\n", ". ", " "]   # от крупных границ к мелким


class Chunker:
    def __init__(self, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> None:
        self._size = chunk_size
        self._overlap = overlap

    def split(self, blocks: list[ParsedBlock]) -> list[ParsedBlock]:
        chunks: list[ParsedBlock] = []
        for block in blocks:
            pieces = self._add_overlap(self._split_text(block.text, SEPARATORS))
            for piece in pieces:
                text = f"{block.section}\n{piece}" if block.section else piece
                chunks.append(ParsedBlock(text=text, page=block.page, section=block.section))
        return chunks

    def _split_text(self, text: str, separators: list[str]) -> list[str]:
        if len(text) <= self._size:              # влезает — не режем
            return [text]
        if not separators:                       # разделители кончились — режем жёстко
            return [text[i:i + self._size] for i in range(0, len(text), self._size)]

        sep, *rest = separators                  # текущий разделитель и остальные
        pieces: list[str] = []
        current = ""
        for part in text.split(sep):
            candidate = f"{current}{sep}{part}" if current else part
            if len(candidate) <= self._size:     # ещё влезает — копим
                current = candidate
                continue
            if current:                          # не влезает — сохраняем накопленное
                pieces.append(current)
            if len(part) > self._size:           # сама часть слишком большая —
                pieces.extend(self._split_text(part, rest))   # режем мельче (рекурсия)
                current = ""
            else:
                current = part
        if current:
            pieces.append(current)
        return pieces

    def _add_overlap(self, pieces: list[str]) -> list[str]:
        result = [pieces[0]]
        for prev, piece in zip(pieces, pieces[1:]):   # пары (предыдущий, текущий)
            tail = prev[-self._overlap:]
            tail = tail[tail.find(" ") + 1:]           # не начинаем с полуслова
            result.append(f"{tail} {piece}")
        return result