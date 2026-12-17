.PHONY: help start stop restart status logs health setup format lint test test-cov clean modal-up modal-down modal-status

# Default target
help: ## Show this help message
	@echo "Available commands:"
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2}'

# Service management
start: ## Start all services
	docker compose up --build -d

stop: ## Stop all services
	docker compose down

restart: ## Restart all services
	docker compose restart

status: ## Show service status
	docker compose ps

logs: ## Show service logs
	docker compose logs -f

# Health checks
health: ## Check all services health
	@echo "Checking service health..."
	@curl -s http://localhost:8000/api/v1/health | jq . || echo "API not responding"
	@curl -s http://localhost:8080/api/v2/monitor/health || echo "Airflow not responding"

# Development
setup: ## Install Python dependencies
	uv sync

format: ## Format code
	uv run ruff format

lint: ## Lint and type check
	uv run ruff check --fix
	uv run mypy src/

test: ## Run tests
	uv run pytest

test-cov: ## Run tests with coverage
	uv run pytest --cov=src --cov-report=html

# Modal GPU service (billed per second while a container is alive)
modal-up: ## Deploy the Modal models service (starts no GPU until a request arrives)
	uv run modal deploy modal_app/models_service.py

modal-down: ## Stop the Modal app: no requests can wake a GPU until modal-up
	uv run modal app stop knowledge-models --yes

modal-status: ## Show Modal apps; Tasks 0 means nothing is billing
	uv run modal app list

# Cleanup
clean: ## Clean up everything
	docker compose down -v
	docker system prune -f