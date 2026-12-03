.PHONY: up down build logs logs_api ps bash makemigrations migrate logs_worker ruff-check ruff-fix ruff-format format mypy test lint tune bench

up:
	docker compose up -d

down:
	docker compose down

build:
	docker compose up -d --build

logs:
	docker compose logs -f

logs_api:
	docker compose logs api --tail=100 -f

ps:
	docker compose ps -a

bash:
	docker compose exec api bash

makemigrations:
	docker compose exec api alembic revision --autogenerate -m "$(m)"

migrate:
	docker compose run --rm migrate

logs_worker:
	docker compose logs worker --tail=100 -f

psql:
	docker compose exec postgres psql -U rag -d rag

ruff-check:
	docker compose exec api ruff check . --no-cache

ruff-fix:
	docker compose exec api ruff check . --fix --no-cache

ruff-format:
	docker compose exec api ruff format --check . --no-cache

format:
	docker compose exec api ruff format . --no-cache

mypy:
	docker compose exec api mypy --no-incremental .

test:
	docker compose exec api pytest -v -p no:cacheprovider

lint: ruff-check ruff-format mypy

tune:
	docker compose exec api python -m scripts.tune_threshold "/corpus/bechmark/bechmark-agentic-references/Dataset categories - queries.csv" scripts/offtopic_questions.txt

bench:
	docker compose exec api python -m scripts.bench_ttft "/corpus/bechmark/bechmark-agentic-references/Dataset categories - queries.csv"
