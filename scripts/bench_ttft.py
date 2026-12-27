import argparse
import asyncio
import json
import random
import statistics
import time
from dataclasses import dataclass
from pathlib import Path

import httpx
from sqlalchemy import select

from app.clients.embeddings import LlamaEmbeddingsClient
from app.core.config import settings
from app.db.session import session_factory
from app.models import Document
from app.repositories.chunk import ChunkRepository
from app.services.ask import build_messages
from app.services.retriever import COSINE_THRESHOLD as SCORE_THRESHOLD
from scripts.eval_search import load_queries, stem

TOP_KS = (2, 3, 5)
PER_K = 10  # замеров на каждое число кусков


@dataclass
class Sample:
    ttft: float  # секунды до первого токена
    prompt_tokens: int
    prefill_speed: float  # ток/с при чтении промпта
    gen_speed: float  # ток/с при генерации


async def measure(http: httpx.AsyncClient, messages: list[dict[str, str]]) -> Sample:
    payload = {
        "messages": messages,
        "temperature": 0.1,
        "max_tokens": 64,
        "stream": True,
        "stream_options": {"include_usage": True},
        "cache_prompt": False,  # каждый раз считаем весь промпт заново
    }
    started = time.perf_counter()
    ttft: float | None = None
    prompt_tokens = 0
    prefill_speed = 0.0
    gen_speed = 0.0

    async with http.stream("POST", "/v1/chat/completions", json=payload) as response:
        response.raise_for_status()
        async for line in response.aiter_lines():
            if not line.startswith("data: "):
                continue
            data = line.removeprefix("data: ")
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            if ttft is None and chunk.get("choices"):
                if chunk["choices"][0].get("delta", {}).get("content"):
                    ttft = time.perf_counter() - started
            if usage := chunk.get("usage"):
                prompt_tokens = usage.get("prompt_tokens", 0)
            if timings := chunk.get("timings"):
                prefill_speed = timings.get("prompt_per_second", 0.0)
                gen_speed = timings.get("predicted_per_second", 0.0)

    if ttft is None:
        raise RuntimeError("model returned no tokens")
    return Sample(ttft, prompt_tokens, prefill_speed, gen_speed)


async def main(csv_path: Path, llm_url: str) -> None:
    queries = load_queries(csv_path)
    client = LlamaEmbeddingsClient(settings.embeddings_base_url)
    results: dict[int, list[Sample]] = {}

    try:
        async with (
            session_factory() as session,
            httpx.AsyncClient(base_url=llm_url, timeout=120) as http,
        ):
            indexed = {stem(name) for name in await session.scalars(select(Document.filename))}
            questions = list(dict.fromkeys(q for _, _, q, exp in queries if exp & indexed))
            random.Random(42).shuffle(questions)  # фиксированный seed: прогон повторяем
            pool = iter(questions)
            repo = ChunkRepository(session)

            async def next_prompt(k: int) -> list[dict[str, str]]:
                """Следующий НОВЫЙ вопрос, который прошёл бы порог."""
                for question in pool:
                    [vector] = await client.embed([question])
                    found = await repo.search(embedding=vector, limit=k)
                    if found and found[0].score >= SCORE_THRESHOLD:
                        return build_messages(question, found)
                raise RuntimeError("not enough questions")

            await measure(http, await next_prompt(3))  # прогрев, результат выбрасываем
            for k in TOP_KS:
                results[k] = [await measure(http, await next_prompt(k)) for _ in range(PER_K)]
    finally:
        await client.aclose()

    header = (
        f"{'chunks':<8}{'prompt tok':>12}{'TTFT median ms':>16}{'TTFT mean ms':>14}"
        f"{'prefill tok/s':>15}{'gen tok/s':>11}"
    )
    print(header)
    for k, samples in results.items():
        print(
            f"{k:<8}"
            f"{statistics.mean(s.prompt_tokens for s in samples):>12.0f}"
            f"{statistics.median(s.ttft for s in samples) * 1000:>16.0f}"
            f"{statistics.mean(s.ttft for s in samples) * 1000:>14.0f}"
            f"{statistics.mean(s.prefill_speed for s in samples):>15.0f}"
            f"{statistics.mean(s.gen_speed for s in samples):>11.0f}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", type=Path)
    parser.add_argument("--llm-url", default=settings.llm_base_url)
    args = parser.parse_args()
    asyncio.run(main(args.csv, args.llm_url))
