.PHONY: run test bench docker-build docker-run

PYTHON ?= python
export PYTHONPATH := src

run:
	$(PYTHON) -m pytest -q && $(PYTHON) -m bond_engine.cli

test:
	$(PYTHON) -m pytest -v

bench:
	$(PYTHON) benchmarks/run_benchmarks.py

docker-build:
	docker build -t yubi-bond-engine .

docker-run: docker-build
	docker run --rm yubi-bond-engine
