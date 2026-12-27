import asyncio
import json
import sys
from collections import Counter

from sqlalchemy import text

from app.db.session import session_factory
from scripts.textmatch import normalize


async def main(path: str) -> None:
    with open(path, encoding="utf-8") as f:
        items = [json.loads(line) for line in f if line.strip()]

    # куски каждой компании: нормализованный текст одной строкой
    chunks: dict[str, list[str]] = {}
    async with session_factory() as session:
        rows = await session.execute(text("SELECT company, text FROM chunks"))
        for company, body in rows:
            chunks.setdefault(company, []).append(" ".join(normalize(body)))

    bad = 0
    for item in items:
        quote = " ".join(normalize(item["quotes"][0]["text"]))
        found = any(quote in chunk for chunk in chunks.get(item["company"], []))
        if not found:
            bad += 1
            print(f"НЕ НАЙДЕНО: [{item['company']}] {item['query']}")

    print(f"\nвсего {len(items)}, не найдено {bad}")
    print("по компаниям:", dict(Counter(i["company"] for i in items)))
    print("по типам:", dict(Counter(i["type"] for i in items)))


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1]))
