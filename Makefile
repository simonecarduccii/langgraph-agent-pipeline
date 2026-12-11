PYTHON ?= python

.PHONY: install lint typecheck test bench check research-data research-eval

install:
	$(PYTHON) -m pip install -e '.[dev]'

lint:
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .

typecheck:
	$(PYTHON) -m mypy

test:
	$(PYTHON) -m pytest

bench:
	$(PYTHON) -m bench

check: lint typecheck test

research-data:
	$(PYTHON) -m research.dataset

research-eval: research-data
	$(PYTHON) -m research.evaluate --split test
