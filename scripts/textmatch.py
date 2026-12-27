import re
import unicodedata


def normalize(text: str) -> list[str]:
    """Текст → список слов: без регистра, пунктуации и переносов слов."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"-\s*\n\s*", "", text)  # inno-⏎vation → innovation
    text = re.sub(r"[\W_]+", " ", text)  # всё, кроме букв и цифр, → пробел
    return text.split()


def trigrams(words: list[str]) -> set[tuple[str, ...]]:
    return {tuple(words[i : i + 3]) for i in range(len(words) - 2)}


def trigram_set(text: str) -> set[tuple[str, ...]]:
    return trigrams(normalize(text))


def coverage(quote: str, text_trigrams: set[tuple[str, ...]]) -> float:
    """Доля словесных троек цитаты, которые есть в тексте (0..1)."""
    q = trigrams(normalize(quote))
    if not q:
        return 0.0
    return len(q & text_trigrams) / len(q)


def quote_found(chunk_text: str, quote: str) -> bool:
    """
    Цитата есть в куске: целиком или хотя
    бы половина её троек (если цитату разрезала граница кусков).
    """
    words = normalize(quote)
    chunk_words = normalize(chunk_text)
    if len(words) < 3:  # слишком короткая для троек: ищем подстроку
        return " ".join(words) in " ".join(chunk_words)
    return coverage(quote, trigrams(chunk_words)) >= 0.5
