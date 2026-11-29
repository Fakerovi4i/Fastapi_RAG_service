.PHONY: up down build logs logs_api ps bash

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
	docker compose ps

bash:
	docker compose exec api bash