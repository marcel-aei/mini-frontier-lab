.PHONY: setup test lint format lessons check quest fixtures record stage platform-up platform-down

KAPITEL ?= 01

setup:
	uv sync
	uv run pre-commit install

test:
	uv run pytest

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff format .
	uv run ruff check --fix .

lessons:
	uv run python scripts/run_notebooks.py

check:
	uv run python scripts/check_lesson.py

quest:
	uv run pytest -m boss $(wildcard akt-*/$(KAPITEL)-*/quest)

fixtures:
	uv run python scripts/make_synthetic_fixtures.py

record:
	EXTERNAL_MODE=record uv run python scripts/record_fixtures.py

# Build-Session eines Kapitels auschecken: make stage KAPITEL=01
stage:
	git fetch origin 'refs/heads/stage/$(KAPITEL)-*:refs/remotes/origin/stage/$(KAPITEL)-*' || true
	git checkout $$(git branch -r --list 'origin/stage/$(KAPITEL)-*' | head -1 | sed 's#origin/##')

platform-up platform-down:
	@echo "Kommt mit Kapitel 18 (platform/)."
