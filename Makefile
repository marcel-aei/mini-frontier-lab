.PHONY: setup test lint format lessons check latex checkpoint exercises fixtures record stage stages platform-up platform-down

CHAPTER ?= 01

setup:
	uv sync
	uv run pre-commit install

test:
	uv run pytest tests act-*/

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

checkpoint:
	uv run pytest -m checkpoint $(wildcard act-*/$(CHAPTER)-*/checkpoint)

# Run the reference solutions of a chapter's exercises: make exercises CHAPTER=01
exercises:
	for f in $(wildcard act-*/$(CHAPTER)-*/solutions/*.py); do echo "== $$f"; uv run python "$$f" || exit 1; done

fixtures:
	uv run python scripts/make_synthetic_fixtures.py

record:
	EXTERNAL_MODE=record uv run python scripts/record_fixtures.py --chapter $(CHAPTER) $(RECORD_ARGS)

# Check out the build session of a chapter: make stage CHAPTER=01
stage:
	git fetch origin 'refs/heads/stage/$(CHAPTER)-*:refs/remotes/origin/stage/$(CHAPTER)-*' || true
	git checkout $$(git branch -r --list 'origin/stage/$(CHAPTER)-*' | head -1 | sed 's#origin/##')

# Every build-session ladder must end at the current commit (code, tests, cassettes)
stages:
	git fetch --no-tags origin '+refs/heads/stage/*:refs/remotes/origin/stage/*'
	uv run python scripts/check_stages.py --require

platform-up platform-down:
	@echo "Arrives with chapter 15 (platform/)."
