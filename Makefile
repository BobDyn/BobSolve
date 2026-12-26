ifeq ($(OS),Windows_NT)
PYTHON ?= python
else
PYTHON ?= python3
endif

.PHONY: install test ci clean
install:
	$(PYTHON) -m pip install -r requirements.txt

test:
	$(PYTHON) -m unittest discover -s tests -v

ci: test

clean:
	find solver tests -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf build/ dist/ *.egg-info .pytest_cache .mypy_cache
