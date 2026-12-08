import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

from app.parsing.registry import parse_file
from scripts.textmatch import coverage, trigram_set

THRESHOLD = 0.8  # цитата «почти дословно» в PDF
PER_COMPANY = 25

_pdf_cache: dict[Path, set] = {}


def pdf_trigrams(path: Path) -> set:
    if path not in _pdf_cache:
        blocks = parse_file(str(path))
        _pdf_cache[path] = trigram_set(" ".join(b.text for b in blocks))
    return _pdf_cache[path]


def verified_quotes(row: dict, corpus: Path) -> list[dict]:
    company = row["Enterprise Name"].strip()
    result = []
    for fact in json.loads(row["Supporting Facts"]):
        pdf = corpus / "datasets" / company / "pdf" / (Path(fact["filename"]).stem + ".pdf")
        if not pdf.exists():
            continue
        if coverage(fact["text"], pdf_trigrams(pdf)) >= THRESHOLD:
            result.append({"filename": pdf.name, "text": fact["text"]})
    return result


def pick(items: list[dict], n: int, rng: random.Random) -> list[dict]:
    """n штук, типы запросов по кругу."""
    by_type: dict[str, list[dict]] = defaultdict(list)
    for item in items:
        by_type[item["type"]].append(item)
    for group in by_type.values():
        rng.shuffle(group)
    picked: list[dict] = []
    while len(picked) < n and any(by_type.values()):
        for t in sorted(by_type):
            if by_type[t] and len(picked) < n:
                picked.append(by_type[t].pop())
    return picked


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_path")
    parser.add_argument("corpus_dir")
    parser.add_argument("out")
    args = parser.parse_args()
    corpus = Path(args.corpus_dir)

    with open(args.csv_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    seen: set[tuple[str, str]] = set()
    unique = []
    for row in rows:
        key = (row["Enterprise Name"].strip(), row["Query"].strip())
        if key not in seen:
            seen.add(key)
            unique.append(row)
    print(f"строк {len(rows)}, без повторов {len(unique)}")

    by_company: dict[str, list[dict]] = defaultdict(list)
    for row in unique:
        quotes = verified_quotes(row, corpus)
        if quotes:
            company = row["Enterprise Name"].strip()
            by_company[company].append(
                {
                    "company": company,
                    "query": row["Query"].strip(),
                    "type": row["Query Type"].strip(),
                    "quotes": quotes,
                }
            )

    rng = random.Random(42)  # фиксированный seed: набор повторяется
    result: list[dict] = []
    for company in sorted(by_company):
        chosen = pick(by_company[company], PER_COMPANY, rng)
        print(f"{company}: подходит {len(by_company[company])}, взято {len(chosen)}")
        result.extend(chosen)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for item in result:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"записано {len(result)} в {out}")


if __name__ == "__main__":
    main()
