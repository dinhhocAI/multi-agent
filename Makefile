.PHONY: up down dev health

up:
	docker-compose -f deploy/docker-compose.yml up -d --build

down:
	docker-compose -f deploy/docker-compose.yml down

dev:
	uv run uvicorn mas_fnb.serving.api:app --app-dir src --reload --port 8000

health:
	curl http://localhost:8000/health
