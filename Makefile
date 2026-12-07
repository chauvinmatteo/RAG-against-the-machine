PYTHON = python3
SRC = src
MYPY_FLAGS = --warn-return-any --warn-unused-ignores --ignore-missing-imports \
--disallow-untyped-defs --check-untyped-defs
VENV = .venv

install:
	uv sync

run:
	uv run $(PYTHON) -m $(SRC) $(ARGS)

debug:
	uv run $(PYTHON) -m pdb -m $(SRC)

clean:
	@rm -rf $$(find . -type d -name "__pycache__") $$(find . -type d -name ".mypy_cache")

lint:
	uv run $(PYTHON) -m flake8 . --exclude $(VENV),data
	uv run $(PYTHON) -m mypy . $(MYPY_FLAGS) --exclude data

lint-strict:
	uv run $(PYTHON) -m flake8 . --exclude $(VENV),data
	uv run $(PYTHON) -m mypy . $(MYPY_FLAGS) --strict --exclude data

.PHONY: install run debug clean lint lint-strict
