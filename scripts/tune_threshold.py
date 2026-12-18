import argparse
import asyncio
import statistics
from pathlib import Path

from sqlalchemy import select

from app.clients.embeddings import EmbeddingsClient, LlamaEmbeddingsClient
from app.core.config import settings
from app.db.session import session_factory
from app.models import Document
from app.repositories.chunk import ChunkRepository
from scripts.eval_search import load_queries, stem

THRESHOLDS = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]


def percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    return ordered[min(int(len(ordered) * p), len(ordered) - 1)]


async def top_scores(
    texts: list[str], client: EmbeddingsClient, repo: ChunkRepository
) -> list[float]:
    """Балл лучшего куска для каждого вопроса."""
    vectors = await client.embed(texts)
    scores: list[float] = []
    for vector in vectors:
        found = await repo.search(embedding=vector, limit=1)
        scores.append(found[0].score if found else 0.0)
    return scores


async def main(csv_path: Path, offtopic_path: Path) -> None:
    queries = load_queries(csv_path)
    lines = offtopic_path.read_text(encoding="utf-8").splitlines()
    offtopic = [line.strip() for line in lines if line.strip()]

    client = LlamaEmbeddingsClient(settings.embeddings_base_url)
    try:
        async with session_factory() as session:
            indexed = {stem(name) for name in await session.scalars(select(Document.filename))}
            repo = ChunkRepository(session)
            in_domain = [q for _, _, q, expected in queries if expected & indexed]
            relevant = await top_scores(in_domain, client, repo)
            irrelevant = await top_scores(offtopic, client, repo)
    finally:
        await client.aclose()

    for name, values in (("in-domain", relevant), ("off-topic", irrelevant)):
        print(
            f"{name:<10} n={len(values):<5} min={min(values):.3f} "
            f"p5={percentile(values, 0.05):.3f} median={statistics.median(values):.3f} "
            f"p95={percentile(values, 0.95):.3f} max={max(values):.3f}"
        )

    print(f"\n{'threshold':<10}{'rejected in-domain':>20}{'passed off-topic':>20}")
    for t in THRESHOLDS:
        rejected = sum(v < t for v in relevant) / len(relevant)
        passed = sum(v >= t for v in irrelevant) / len(irrelevant)
        print(f"{t:<10.2f}{rejected:>20.1%}{passed:>20.1%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", type=Path)
    parser.add_argument("offtopic", type=Path)
    args = parser.parse_args()
    asyncio.run(main(args.csv, args.offtopic))
