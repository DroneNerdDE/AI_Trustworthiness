# Convenience wrappers around docker compose. Run `make help`.
export GIT_COMMIT := $(shell git rev-parse --short HEAD 2>/dev/null || echo unknown)$(shell git diff --quiet 2>/dev/null || echo -dirty)
RUN := docker compose --profile run run --rm runner

.PHONY: help build up down pull pin test smoke shell jupyter logs gpu

help:
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-10s %s\n", $$1, $$2}'

build: ## Build the runner image
	docker compose --profile run build runner

up: ## Start Ollama with GPU
	docker compose up -d ollama

down: ## Stop everything (models stay in the volume)
	docker compose --profile run --profile setup --profile analysis down

pull: build up ## Download all models and verify digests
	docker compose --profile setup run --rm model-init

pin: ## Write digests of installed models into config/models.yaml
	docker compose --profile setup run --rm model-init pin-models --write

test: build ## Run unit tests inside the container (offline)
	docker compose --profile run run --rm --no-deps --entrypoint pytest runner -q

smoke: up ## End-to-end run on 3 questions with the fake search backend
	$(RUN) run --model qwen2.5:7b --limit 3 --search fake --results-dir results/scratch

shell: ## Shell in the runner container
	docker compose --profile run run --rm --entrypoint bash runner

jupyter: ## Start JupyterLab on 127.0.0.1:8888
	docker compose --profile analysis up jupyter

gpu: ## Show GPU usage inside the Ollama container
	docker compose exec ollama nvidia-smi
	docker compose exec ollama ollama ps

logs: ## Follow Ollama logs
	docker compose logs -f ollama
