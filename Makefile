.PHONY: install run test clean

install:
	python -m pip install -e ".[dev]"

run:
	python -m riskscore

test:
	pytest

clean:
	rm -rf artifacts .pytest_cache build dist *.egg-info
