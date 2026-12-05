PYTHON ?= python3
VENV ?= .venv
PIP := $(VENV)/bin/pip
PY := $(VENV)/bin/python

.PHONY: install install-test test lint type check run start stop status logs docker-up docker-down docker-logs reproduce release-check release-static evolution-bench experiment-bench multilevel-bench observation-bench competence-bench understanding-bench

install:
	$(PYTHON) -m venv $(VENV)
	$(PIP) install --upgrade pip
	$(PIP) install -e ".[data]"

install-test:
	$(PYTHON) -m venv $(VENV)
	$(PIP) install --upgrade pip
	$(PIP) install -e ".[test,data]"

test:
	$(PY) -m pytest -q

lint:
	$(PY) -m pyflakes nia tests benchmarks

type:
	$(PY) -m mypy nia benchmarks

check: test lint type release-static

evolution-bench:
	$(PY) -m benchmarks.evolution_bench

experiment-bench:
	$(PY) -m benchmarks.experiment_bench

multilevel-bench:
	$(PY) -m benchmarks.multilevel_bench

observation-bench:
	$(PY) -m benchmarks.observation_bench

competence-bench:
	$(PY) -m benchmarks.competence_bench

understanding-bench:
	$(PY) -m benchmarks.understanding_bench

reproduce:
	$(PY) -m benchmarks.reproduce --check

release-static:
	$(PY) -m benchmarks.release_check --static-only

release-check:
	$(PY) -m benchmarks.release_check --full

run:
	$(PY) -m nia.supervise --allow-external --duration 7d

start:
	sudo systemctl start nia-supervisor

stop:
	sudo deploy/stop.sh

status:
	sudo deploy/status.sh

logs:
	sudo tail -f /var/log/nia/supervisor.log

docker-up:
	docker compose up -d --build

docker-down:
	docker compose down

docker-logs:
	docker compose logs -f
