import argparse
import asyncio
import secrets

from app.db.session import session_factory
from app.models import ApiKey


async def main(company: str) -> None:
    key = secrets.token_urlsafe(32)
    async with session_factory() as session:
        session.add(ApiKey(key=key, company=company.strip()))
        await session.commit()
    print(f"company: {company}\nkey:     {key}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("company")
    asyncio.run(main(parser.parse_args().company))
