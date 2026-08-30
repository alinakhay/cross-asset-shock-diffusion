.PHONY: install test lint typecheck sample data research report all
PYTHON ?= python3
CONFIG ?= configs/default.yaml
install:
	$(PYTHON) -m pip install -e '.[dev,opt]'
test:
	$(PYTHON) -m pytest
lint:
	$(PYTHON) -m ruff check .
typecheck:
	$(PYTHON) -m mypy
sample:
	shockdiff pipeline run --config configs/default.yaml --synthetic
data:
	shockdiff data download --config configs/etf_research.yaml
research:
	shockdiff pipeline run --config $(CONFIG)
report:
	shockdiff report build --config $(CONFIG)
all: lint typecheck test sample
