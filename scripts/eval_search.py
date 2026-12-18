import argparse
import asyncio
import csv
import json
from collections import defaultdict
from pathlib import Path

from sqlalchemy import select

from app.clients.embeddings import LlamaEmbeddingsClient
from app.core.config import settings
from app.db.session import session_factory
from app.models import Document
from app.repositories.chunk import ChunkRepository

KS = (1, 3, 5, 10)


def stem(filename: str) -> str:
    return Path(filename).stem.lower()  # "Careers.pdf" → "careers"


def load_queries(path: Path) -> list[tuple[str, str, str, set[str]]]:
    rows = []
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):  # строка → словарь {колонка: значение}
            facts = json.loads(row["Supporting Facts"])
            expected = {stem(fact["filename"]) for fact in facts}
            rows.append((row["Enterprise Name"], row["Query Type"], row["Query"], expected))
    return rows


async def main(csv_path: Path, use_company: bool) -> None:
    queries = load_queries(csv_path)
    client = LlamaEmbeddingsClient(settings.embeddings_base_url)
    hits: dict[str, list[int]] = defaultdict(lambda: [0] * len(KS))
    totals: dict[str, int] = defaultdict(int)
    skipped = 0

    try:
        vectors = await client.embed([q for _, _, q, _ in queries])  # все вопросы батчами
        async with session_factory() as session:
            indexed = {stem(name) for name in await session.scalars(select(Document.filename))}
            repo = ChunkRepository(session)

            for (company, qtype, _, expected), vector in zip(queries, vectors, strict=True):
                if not expected & indexed:  # нужного документа нет в базе
                    skipped += 1
                    continue
                found = await repo.search(
                    embedding=vector, limit=max(KS), company=company if use_company else None
                )
                found_stems = [stem(c.filename) for c in found]
                for i, k in enumerate(KS):
                    if expected & set(found_stems[:k]):  # пересечение множеств
                        hits[qtype][i] += 1
                        hits["ALL"][i] += 1
                totals[qtype] += 1
                totals["ALL"] += 1
    finally:
        await client.aclose()

    print(f"queries: {len(queries)}, evaluated: {totals['ALL']}, skipped: {skipped}")
    print(f"{'type':<15}{'n':>5}" + "".join(f"{'hit@' + str(k):>9}" for k in KS))
    for qtype in sorted(totals):
        row = "".join(f"{hits[qtype][i] / totals[qtype]:>9.0%}" for i in range(len(KS)))
        print(f"{qtype:<15}{totals[qtype]:>5}{row}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", type=Path)
    parser.add_argument(
        "--company", action="store_true", help="фильтровать поиск по компании вопроса"
    )
    args = parser.parse_args()
    asyncio.run(main(args.csv, args.company))
