from collections.abc import AsyncIterator

import pytest
from sqlalchemy import text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.core.config import settings
from app.db.base import Base
from app.models import Chunk, Document
from app.repositories.chunk import ChunkRepository, idf
from app.repositories.document import DocumentRepository
from app.services.retriever import Retriever

pytestmark = pytest.mark.integration

TEST_DB = "rag_test"
VECTOR = [1.0] + [0.0] * 1023  # вектор не важен: проверяем только полнотекст
VECTOR_ZX = [1.0] + [0.0] * 1023
VECTOR_AVENTRO = [0.0, 1.0] + [0.0] * 1022  # перпендикулярен VECTOR_ZX: косинус 0


@pytest.fixture
async def session() -> AsyncIterator[AsyncSession]:
    base_url = make_url(settings.database_url)
    admin = create_async_engine(base_url.set(database="postgres"), isolation_level="AUTOCOMMIT")
    async with admin.connect() as conn:
        await conn.execute(text(f"DROP DATABASE IF EXISTS {TEST_DB}"))
        await conn.execute(text(f"CREATE DATABASE {TEST_DB}"))

    engine = create_async_engine(base_url.set(database=TEST_DB))
    async with engine.begin() as conn:
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        await conn.run_sync(Base.metadata.create_all)

    async with async_sessionmaker(engine, expire_on_commit=False)() as s:
        yield s

    await engine.dispose()
    async with admin.connect() as conn:
        await conn.execute(text(f"DROP DATABASE IF EXISTS {TEST_DB}"))
    await admin.dispose()


async def add_document(
    session: AsyncSession,
    company: str,
    name: str,
    texts: list[str],
    vector: list[float] = VECTOR,
) -> int:
    doc = Document(
        company=company, filename=name, file_path=f"/tmp/{name}", content_hash=name, status="done"
    )
    session.add(doc)
    await session.flush()
    session.add_all(
        Chunk(document_id=doc.id, company=company, chunk_index=i, text=t, embedding=vector)
        for i, t in enumerate(texts)
    )
    await session.commit()
    return doc.id


async def test_new_document_is_counted_in_idf(session: AsyncSession) -> None:
    repo = ChunkRepository(session)
    await add_document(session, "ACME", "a.pdf", ["rare common", "plain common", "other common"])

    # до загрузки: N=3, rare в 1 куске, common в 3
    hits = await repo.search_fulltext_idf(query="rare common", limit=10, company="ACME")
    assert hits[0].text == "rare common"
    assert hits[0].score == pytest.approx(idf(3, 1) + idf(3, 3))
    assert await repo.search_fulltext_idf(query="zebra", limit=10, company="ACME") == []

    await add_document(session, "ACME", "b.pdf", ["rare zebra"])

    # после загрузки: N=4, rare в 2 кусках, common в 3; новое слово zebra находится
    hits = await repo.search_fulltext_idf(query="rare common", limit=10, company="ACME")
    scores = {h.text: h.score for h in hits}
    assert scores["rare common"] == pytest.approx(idf(4, 2) + idf(4, 3))

    zebra = await repo.search_fulltext_idf(query="zebra", limit=10, company="ACME")
    assert len(zebra) == 1
    assert zebra[0].score == pytest.approx(idf(4, 1))


async def seed_two_companies(session: AsyncSession) -> int:
    zx_id = await add_document(
        session,
        "ZX Bank",
        "loans.pdf",
        ["credit loans interest rate", "personal credit offer"],
        VECTOR_ZX,
    )
    await add_document(
        session, "Aventro Motors", "cars.pdf", ["car engine power", "diesel hybrid"], VECTOR_AVENTRO
    )
    return zx_id


async def test_search_never_returns_other_company_chunks(session: AsyncSession) -> None:
    await seed_two_companies(session)
    repo = ChunkRepository(session)

    vector_hits = await repo.search(embedding=VECTOR_ZX, limit=10, company="Aventro Motors")
    text_hits = await repo.search_fulltext(query="credit loans", limit=10, company="Aventro Motors")
    idf_hits = await repo.search_fulltext_idf(
        query="credit loans", limit=10, company="Aventro Motors"
    )

    assert {h.company for h in vector_hits} == {"Aventro Motors"}  # векторный поиск
    assert text_hits == []  # полнотекстовый на ts_rank
    assert idf_hits == []  # полнотекстовый с IDF


async def test_credit_question_from_aventro_gets_no_bank_sources(session: AsyncSession) -> None:
    await seed_two_companies(session)
    retriever = Retriever(ChunkRepository(session), hybrid=True)

    # вопрос про кредиты: вектор похож на ZX Bank, но спрашивает пользователь Aventro Motors
    result = await retriever.search(
        query="What credit loans does the bank offer?",
        embedding=VECTOR_ZX,
        limit=3,
        company="Aventro Motors",
    )

    assert all(c.company == "Aventro Motors" for c in result.chunks)
    assert not result.relevant  # косинус 0 < 0.55 → «не знаю»


async def test_foreign_document_is_not_visible(session: AsyncSession) -> None:
    zx_doc_id = await seed_two_companies(session)
    repo = DocumentRepository(session)

    assert await repo.get_for_company(zx_doc_id, "Aventro Motors") is None  # → 404 в API
    own = await repo.get_for_company(zx_doc_id, "ZX Bank")
    assert own is not None
    assert own.id == zx_doc_id


async def test_company_filter_is_applied_before_limit(session: AsyncSession) -> None:
    # у ZX Bank кусков больше, чем limit, и они ближе к запросу, чем куски Aventro
    await add_document(
        session,
        "ZX Bank",
        "loans.pdf",
        [f"credit loans offer {i}" for i in range(10)],
        VECTOR_ZX,
    )
    await add_document(
        session,
        "Aventro Motors",
        "cars.pdf",
        ["credit card for engine", "diesel hybrid"],
        VECTOR_AVENTRO,
    )
    repo = ChunkRepository(session)
    limit = 5

    vector_hits = await repo.search(embedding=VECTOR_ZX, limit=limit, company="Aventro Motors")
    text_hits = await repo.search_fulltext(
        query="credit loans offer", limit=limit, company="Aventro Motors"
    )
    idf_hits = await repo.search_fulltext_idf(
        query="credit loans offer", limit=limit, company="Aventro Motors"
    )

    # если фильтр переедет после LIMIT, чужие куски вытеснят свои и результат опустеет
    assert len(vector_hits) == 2
    assert len(text_hits) == 1
    assert len(idf_hits) == 1
    assert {h.company for h in vector_hits + text_hits + idf_hits} == {"Aventro Motors"}
