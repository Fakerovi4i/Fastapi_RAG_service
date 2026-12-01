.PHONY: up down build logs logs_api ps bash makemigrations migrate logs_worker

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