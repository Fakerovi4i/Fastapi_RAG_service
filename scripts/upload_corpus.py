import argparse
import json
from pathlib import Path

import httpx


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload RAG-Multi-Corpus PDFs")
    parser.add_argument("datasets", type=Path, help="путь к RAG-Multi-Corpus/datasets")
    parser.add_argument("--keys", type=Path, required=True, help='JSON {"компания": "ключ"}')
    parser.add_argument("--api", default="http://localhost:8000")
    args = parser.parse_args()

    keys: dict[str, str] = json.loads(args.keys.read_text(encoding="utf-8"))
    stats = {"created": 0, "duplicate": 0, "error": 0, "no_key": 0}

    with httpx.Client(base_url=args.api, timeout=30) as client:
        for company_dir in sorted(p for p in args.datasets.iterdir() if p.is_dir()):
            key = keys.get(company_dir.name)
            if key is None:
                print(f"нет ключа для {company_dir.name}, пропускаю")
                stats["no_key"] += 1
                continue
            for pdf in sorted((company_dir / "pdf").glob("*.pdf")):
                with pdf.open("rb") as f:
                    response = client.post(
                        "/documents",
                        files={"file": (pdf.name, f, "application/pdf")},
                        headers={"X-API-Key": key},
                    )
                if response.status_code == 202:
                    stats["created"] += 1
                elif response.status_code == 200:
                    stats["duplicate"] += 1
                else:
                    stats["error"] += 1
                    print(
                        f"[{response.status_code}] {company_dir.name}/{pdf.name}: {response.text}"
                    )

    print(stats)


if __name__ == "__main__":
    main()
