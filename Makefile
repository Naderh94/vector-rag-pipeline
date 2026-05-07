.PHONY: install test lint format docker-build docker-run clean

install:
	pip install -e ".[dev]"

test:
	pytest tests/ -v --tb=short

lint:
	ruff check src/ tests/
	ruff format --check src/ tests/

format:
	ruff format src/ tests/

docker-build:
	docker build -t vector-rag-pipeline .

docker-run:
	docker run -p 8000:8000 \
		-e OPENAI_API_KEY=$$OPENAI_API_KEY \
		-e CHROMA_HOST=chromadb \
		vector-rag-pipeline

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	rm -rf dist/ *.egg-info/ .mypy_cache/ .ruff_cache/
