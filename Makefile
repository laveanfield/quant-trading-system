# Uses .RECIPEPREFIX so recipes do not need literal tab characters.
.RECIPEPREFIX = >
.PHONY: help install install-dev lint format docstyle test test-unit test-e2e test-fast coverage check ingest signals clean

PYTHON ?= python
PYTEST ?= $(PYTHON) -m pytest
RUFF ?= ruff
PYDOCLINT ?= $(PYTHON) -m pydoclint.main

help:
> @echo "Available targets:"
> @echo "  make install      - Install runtime dependencies and editable package"
> @echo "  make install-dev  - Install runtime + dev tools (ruff, pydoclint, pytest, pytest-cov)"
> @echo "  make lint         - Run ruff linter across the repo"
> @echo "  make format       - Format code and auto-fix lint issues with ruff"
> @echo "  make docstyle     - Validate Google-style docstrings with pydoclint"
> @echo "  make test         - Run full pytest suite (unit + e2e)"
> @echo "  make test-unit    - Run isolated unit tests only"
> @echo "  make test-e2e     - Run end-to-end pipeline and CLI tests only"
> @echo "  make test-fast    - Run pytest without coverage"
> @echo "  make coverage     - Run pytest with branch coverage report (terminal + HTML)"
> @echo "  make check        - Run lint, docstyle, and full test suite"
> @echo "  make ingest       - Run data ingestion script"
> @echo "  make signals      - Export ML and pairs signals to data/processed/signals/"
> @echo "  make clean        - Remove caches and build artifacts"

install:
> $(PYTHON) -m pip install --upgrade pip
> $(PYTHON) -m pip install -r requirements.txt
> $(PYTHON) -m pip install -e .

install-dev: install
> $(PYTHON) -m pip install -e ".[dev]"

lint:
> $(RUFF) check .

format:
> $(RUFF) format .
> $(RUFF) check --fix .

docstyle:
> $(PYDOCLINT) src scripts tests

test:
> $(PYTEST) tests/ -v

test-unit:
> $(PYTEST) tests/unit -m unit -v

test-e2e:
> $(PYTEST) tests/e2e -m e2e -v

test-fast:
> $(PYTEST) tests/ --no-cov

coverage:
> $(PYTEST) tests/ --cov=src --cov-branch --cov-report=term-missing --cov-report=html

check: lint docstyle test

ingest:
> $(PYTHON) scripts/data_ingestion.py

signals:
> $(PYTHON) scripts/export_signals.py

clean:
> rm -rf .pytest_cache .ruff_cache .coverage htmlcov build dist *.egg-info
> find . -name "__pycache__" -type d -prune -exec rm -rf {} +
