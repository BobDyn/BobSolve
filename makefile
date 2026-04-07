# Detect Python executable name

ifeq ($(OS),Windows_NT)
	PYTHON := $(shell where python 2>nul)
ifeq ($(PYTHON),)
	PYTHON := $(shell where python3 2>nul)
endif
else
	PYTHON := $(shell command -v python 2>/dev/null || command -v python3 2>/dev/null)
endif

ifndef PYTHON
	$(error Python not found)
endif

PIP := $(PYTHON) -m pip

.PHONY: install
install:
	$(PIP) install -r requirements.txt

.PHONY: clean
clean:
	@echo "Cleaning cache and build files..."
	find . -type d -name "**pycache**" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	rm -rf build/ dist/ *.egg-info .pytest_cache .mypy_cache
