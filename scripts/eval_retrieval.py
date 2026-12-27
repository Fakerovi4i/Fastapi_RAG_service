import argparse
import asyncio
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from app.clients.embeddings import LlamaEmbeddingsClient
from app.clients.reranker import LlamaRerankerClient
from app.core.config import settings
from app.db.session import session_factory
from app.dto.chunk import FoundChunk
from app.repositories.chunk import ChunkRepository
from app.services.hybrid_search import HybridSearch
from app.services.reranking import rerank
from scripts.textmatch import quote_found

TOP = 10
CANDIDATES = 30  # сколько кандидатов отдаём реранкеру
MISS = TOP + 1  # «не найдено» хуже любой позиции
RESULTS_DIR = Path("scripts/results")


def first_hit(chunks: list[FoundChunk], quotes: list[dict[str, str]]) -> int | None:
    """Позиция первого куска (с 1), где есть хоть одна цитата."""
    for pos, chunk in enumerate(chunks, start=1):
        if any(quote_found(chunk.text, q["text"]) for q in quotes):
            return pos
    return None


def percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(len(ordered) * p))]


def summarize(rows: list[dict[str, Any]]) -> str:
    n = len(rows)
    hit5 = sum(1 for r in rows if r["pos"] is not None and r["pos"] <= 5) / n
    mrr = sum(1 / r["pos"] for r in rows if r["pos"] is not None) / n
    times = [r["ms"] for r in rows]
    return (
        f"n={n:3d}  hit@5={hit5:.2f}  MRR={mrr:.3f}  "
        f"p50={percentile(times, 0.5):.0f}мс  p95={percentile(times, 0.95):.0f}мс"
    )


def compare(rows: list[dict[str, Any]], baseline: dict[str, int | None]) -> str:
    better = worse = 0
    for r in rows:
        new = r["pos"] or MISS
        old = baseline.get(r["key"]) or MISS
        better += new < old
        worse += new > old
    return f"лучше: {better}, хуже: {worse}, без изменений: {len(rows) - better - worse}"


async def run(set_path: str, config: str) -> None:
    items = [
        json.loads(line)
        for line in Path(set_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    embeddings = LlamaEmbeddingsClient(settings.embeddings_base_url)
    reranker = LlamaRerankerClient(settings.reranker_base_url)
    rows: list[dict[str, Any]] = []
    try:
        async with session_factory() as session:
            repo = ChunkRepository(session)
            hybrid = HybridSearch(repo, use_idf=config.startswith("hybrid_idf"))
            for item in items:
                start = time.perf_counter()
                [vector] = await embeddings.embed([item["query"]])
                use_rerank = config.endswith("_rerank")
                base = config.removesuffix("_rerank")
                limit = CANDIDATES if use_rerank else TOP
                if base == "vector":
                    found = await repo.search(
                        embedding=vector, limit=limit, company=item["company"]
                    )
                else:  # hybrid_rank, hybrid_idf
                    found = await hybrid.search(
                        query=item["query"],
                        embedding=vector,
                        limit=limit,
                        company=item["company"],
                    )
                if use_rerank:
                    found = await rerank(reranker, item["query"], found, TOP)
                ms = (time.perf_counter() - start) * 1000
                rows.append(
                    {
                        "key": f"{item['company']}|{item['query']}",
                        "type": item["type"],
                        "pos": first_hit(found, item["quotes"]),
                        "ms": ms,
                    }
                )
    finally:
        await embeddings.aclose()
        await reranker.aclose()

    print(f"\n=== {config} на {set_path} ===")
    print("всего:   ", summarize(rows))
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_type[r["type"]].append(r)
    for t in sorted(by_type):
        print(f"{t:9s}", summarize(by_type[t]))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    baseline_file = RESULTS_DIR / f"vector_{Path(set_path).stem}.json"
    positions = {r["key"]: r["pos"] for r in rows}
    if config == "vector":
        baseline_file.write_text(json.dumps(positions, ensure_ascii=False), encoding="utf-8")
        print("(это база для сравнения «лучше / хуже»)")
    elif baseline_file.exists():
        print(
            "против векторов:", compare(rows, json.loads(baseline_file.read_text(encoding="utf-8")))
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("set_path")
    parser.add_argument("--config", default="vector")
    args = parser.parse_args()
    asyncio.run(run(args.set_path, args.config))


if __name__ == "__main__":
    main()
