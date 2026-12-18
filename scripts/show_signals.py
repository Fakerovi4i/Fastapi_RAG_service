import argparse
import asyncio
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import select

from app.clients.embeddings import LlamaEmbeddingsClient
from app.clients.reranker import LlamaRerankerClient
from app.core.config import settings
from app.db.session import session_factory
from app.dto.chunk import FoundChunk
from app.models import Chunk
from app.repositories.chunk import ChunkRepository
from app.services.hybrid_search import HybridSearch
from app.services.reranking import rerank
from app.services.retriever import CANDIDATES
from scripts.eval_retrieval import first_hit

EXAMPLES = [
    ("ZX Bank", "fuel surcharge waiver card"),
    ("ZX Bank", "fuel surcharge waiver"),
    ("Velvera Technologies", "Velvera Pencil double-tap eraser"),
    ("Velvera Technologies", "stylus eraser"),
    ("CloudWay-24", "What is the capital of France?"),
]


@dataclass
class Row:
    label: str
    rerank: float
    cos_top: float  # косинус куска, который выбрал реранкер
    cos_max: float  # лучший косинус среди всех кусков компании
    cover: float  # доля слов запроса в куске реранкера
    chunk: FoundChunk | None


RULES: dict[str, Callable[[Row], bool]] = {
    "rerank ≥ 0 (сейчас)": lambda r: r.rerank >= 0.0,
    "cover ≥ 0.55": lambda r: r.cover >= 0.55,
    "rerank ≥ 1.0 или cover ≥ 0.55": lambda r: r.rerank >= 1.0 or r.cover >= 0.55,
    "(rerank ≥ 1.0 и cover ≥ 0.3) или cover ≥ 0.55": lambda r: (
        (r.rerank >= 1.0 and r.cover >= 0.3) or r.cover >= 0.55
    ),
}


def line(r: Row) -> str:
    return f"{r.rerank:6.2f} | {r.cos_top:5.2f} | {r.cos_max:5.2f} | {r.cover:5.2f} | {r.label}"


def summary(name: str, values: list[float]) -> None:
    v = sorted(values)
    n = len(v)
    print(
        f"  {name:8s} min={v[0]:6.2f} p10={v[n // 10]:6.2f} med={v[n // 2]:6.2f} max={v[-1]:6.2f}"
    )


async def main(found_paths: list[str], offtopic_paths: list[str]) -> None:
    emb = LlamaEmbeddingsClient(settings.embeddings_base_url)
    rr = LlamaRerankerClient(settings.reranker_base_url)

    async with session_factory() as session:
        repo = ChunkRepository(session)
        hybrid = HybridSearch(repo, use_idf=True)
        companies = sorted((await session.scalars(select(Chunk.company).distinct())).all())

        async def signals(query: str, company: str, label: str) -> Row:
            [vec] = await emb.embed([query])
            cands = await hybrid.search(
                query=query, embedding=vec, limit=CANDIDATES, company=company
            )
            ranked = await rerank(rr, query, cands, 1)
            if not ranked:
                return Row(label, -99.0, 0.0, 0.0, 0.0, None)
            top = ranked[0]
            best = await repo.search(embedding=vec, limit=1, company=company)
            return Row(
                label,
                top.score,
                await repo.cosine_of(top.chunk_id, vec),
                best[0].score if best else 0.0,
                await repo.query_coverage(query=query, chunk_id=top.chunk_id, company=company),
                top,
            )

        print("ПРИМЕРЫ РЕВЬЮ: rerank | cos(куска) | cos(лучший) | cover | запрос")
        examples: list[Row] = []
        for company, query in EXAMPLES:
            row = await signals(query, company, f"[{company}] {query}")
            examples.append(row)
            print(line(row))

        good: list[Row] = []
        total = 0
        for path in found_paths:
            for raw in Path(path).read_text(encoding="utf-8").splitlines():
                if not raw.strip():
                    continue
                item = json.loads(raw)
                total += 1
                row = await signals(
                    item["query"], item["company"], f"[{item['company']}] {item['query']}"
                )
                if row.chunk is not None and first_hit([row.chunk], item["quotes"]) == 1:
                    good.append(row)

        off: list[Row] = []
        for path in offtopic_paths:
            for raw in Path(path).read_text(encoding="utf-8").splitlines():
                question = raw.strip()
                if not question:
                    continue
                for company in companies:
                    off.append(await signals(question, company, f"[{company}] {question}"))

    await emb.aclose()
    await rr.aclose()

    if good:
        print(f"\nНАЙДЕННЫЕ (верный кусок первым): {len(good)} из {total}")
        summary("rerank", [r.rerank for r in good])
        summary("cos", [r.cos_top for r in good])
        summary("cover", [r.cover for r in good])
        print("  самые низкие cover:")
        for r in sorted(good, key=lambda x: x.cover)[:8]:
            print("   ", line(r))
    if off:
        print(f"\nПОСТОРОННИЕ: {len(off)} проверок, 12 с самым высоким cover")
        for r in sorted(off, key=lambda x: x.cover, reverse=True)[:12]:
            print("   ", line(r))

    print("\nПРАВИЛА: съедено среди найденных | дошло из посторонних | примеры ревью")
    for name, rule in RULES.items():
        eaten = sum(not rule(r) for r in good)
        leaked = sum(rule(r) for r in off)
        decisions = " ".join("да" if rule(r) else "нет" for r in examples)
        print(f"  {name}: {eaten}/{len(good)} | {leaked}/{len(off)} | {decisions}")

    third = list(RULES.values())[2]
    print("\nсъедено правилом «rerank ≥ 1.0 или cover ≥ 0.55»:")
    for r in good:
        if not third(r):
            print("   ", line(r))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--found", nargs="*", default=[])
    parser.add_argument("--offtopic", nargs="*", default=[])
    args = parser.parse_args()
    asyncio.run(main(args.found, args.offtopic))
