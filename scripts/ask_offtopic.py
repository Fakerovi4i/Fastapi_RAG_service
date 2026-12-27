import argparse
import json
from pathlib import Path

import httpx

NOT_FOUND = "Не знаю"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Посторонние вопросы через /ask: что ответила модель"
    )
    parser.add_argument("questions", type=Path)
    parser.add_argument("--keys", type=Path, required=True, help='JSON {"компания": "ключ"}')
    parser.add_argument("--api", default="http://localhost:8000")
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()

    keys: dict[str, str] = json.loads(args.keys.read_text(encoding="utf-8"))
    questions = [
        q.strip() for q in args.questions.read_text(encoding="utf-8").splitlines() if q.strip()
    ]

    total = 0
    answered = 0
    with httpx.Client(base_url=args.api, timeout=120) as client:
        for company, key in keys.items():
            for question in questions:
                for _ in range(args.repeat):
                    total += 1
                    response = client.post(
                        "/ask", json={"question": question}, headers={"X-API-Key": key}
                    )
                    response.raise_for_status()
                    data = response.json()
                    if data["answer"].startswith(NOT_FOUND):
                        continue
                    answered += 1
                    sources = ", ".join(
                        f"{s['filename']} (стр. {s['page']})" for s in data["sources"][:2]
                    )
                    print(f"[{company}] {question}\n   → {data['answer']}\n   источники: {sources}")

    print(f"\nвсего {total}, модель ответила по существу: {answered}")


if __name__ == "__main__":
    main()
