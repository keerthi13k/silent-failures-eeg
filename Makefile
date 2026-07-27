.PHONY: install test lint format check

install:
	pip install -e ".[dev]"

test:
	pytest --cov=silent_failures --cov-report=term-missing

lint:
	ruff check src/ tests/

format:
	black src/ tests/

check: lint test
