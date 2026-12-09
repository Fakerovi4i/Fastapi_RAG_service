import asyncio
import random

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import session_factory

PER_KIND = 20  # слов с цифрами и слов без цифр на компанию


async def snippet(session: AsyncSession, company: str, word: str) -> str:
    result = await session.execute(
        text("SELECT text FROM chunks WHERE company = :c AND text ILIKE :p LIMIT 1"),
        {"c": company, "p": f"%{word}%"},
    )
    chunk = result.scalar()
    if not chunk:
        return ""
    i = max(chunk.lower().find(word), 0)
    return " ".join(chunk[max(0, i - 50) : i + 60].split())


async def main() -> None:
    rng = random.Random(1)
    async with session_factory() as session:
        companies = (
            (await session.execute(text("SELECT DISTINCT company FROM chunks ORDER BY 1")))
            .scalars()
            .all()
        )
        for company in companies:
            inner = (
                "SELECT to_tsvector('simple', text) FROM chunks WHERE company = '"
                + company.replace("'", "''")
                + "'"
            )
            rows = (
                await session.execute(
                    text(
                        "SELECT word, ndoc FROM ts_stat(:q) WHERE ndoc <= 3 AND length(word) >= 4"
                    ),
                    {"q": inner},
                )
            ).all()
            with_digits = [r for r in rows if any(ch.isdigit() for ch in r.word)]
            without = [r for r in rows if not any(ch.isdigit() for ch in r.word)]
            print(f"\n===== {company} (редких слов: {len(rows)}) =====")
            for group in (with_digits, without):
                for r in rng.sample(group, min(PER_KIND, len(group))):
                    print(
                        f"{r.word} | кусков: {r.ndoc} |"
                        f" ...{await snippet(session, company, r.word)}..."
                    )


if __name__ == "__main__":
    asyncio.run(main())
