.PHONY: up down build logs logs_api ps bash makemigrations migrate logs_worker ruff-check ruff-fix ruff-format format mypy test lint tune bench check-corpus tune eval bench build-bench eval-docs create-key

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

CORPUS_DIR ?= ../RAG-Multi-Corpus
CORPUS_CSV := /corpus/bechmark/bechmark-agentic-references/Dataset categories - queries.csv
RUN_CORPUS = docker compose run --rm --no-deps -v "$(abspath $(CORPUS_DIR)):/corpus:ro" api

check-corpus:
	@test -d "$(CORPUS_DIR)" || (echo "Корпус не найден: $(CORPUS_DIR). Запусти: make $(MAKECMDGOALS) CORPUS_DIR=/путь/к/RAG-Multi-Corpus" && exit 1)

tune: check-corpus
	$(RUN_CORPUS) python -m scripts.tune_threshold "$(CORPUS_CSV)" scripts/sets/offtopic_questions.txt

eval-docs: check-corpus
	$(RUN_CORPUS) python -m scripts.eval_search "$(CORPUS_CSV)"

bench: check-corpus
	$(RUN_CORPUS) python -m scripts.bench_ttft "$(CORPUS_CSV)"

build-bench: check-corpus
	$(RUN_CORPUS) python -m scripts.build_bench_set "$(CORPUS_CSV)" /corpus scripts/sets/bench.jsonl

SET ?= scripts/sets/bench.jsonl
CONFIG ?= vector
eval:
	docker compose exec -T api python -m scripts.eval_retrieval $(SET) --config $(CONFIG)

create-key:
	@test -n "$(COMPANY)" || (echo 'Запусти: make create-key COMPANY="ZX Bank"' && exit 1)
	docker compose exec -T api python -m scripts.create_api_key "$(COMPANY)"
