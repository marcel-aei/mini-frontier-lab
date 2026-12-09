.PHONY: setup test lint format lessons check latex quest fixtures record stage platform-up platform-down

CHAPTER ?= 01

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

# Render every notebook formula with KaTeX (VS Code) and MathJax (Colab, GitHub); needs Node
latex:
	cd scripts/latex && npm ci --silent && node check_latex.mjs

quest:
	uv run pytest -m boss $(wildcard act-*/$(CHAPTER)-*/quest)

fixtures:
	uv run python scripts/make_synthetic_fixtures.py

record:
	EXTERNAL_MODE=record uv run python scripts/record_fixtures.py

# Check out the build session of a chapter: make stage CHAPTER=01
stage:
	git fetch origin 'refs/heads/stage/$(CHAPTER)-*:refs/remotes/origin/stage/$(CHAPTER)-*' || true
	git checkout $$(git branch -r --list 'origin/stage/$(CHAPTER)-*' | head -1 | sed 's#origin/##')

platform-up platform-down:
	@echo "Arrives with chapter 18 (platform/)."
