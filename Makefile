.PHONY: download inspect preprocess test build dev prod

PYTHON ?= .venv/Scripts/python.exe

download:
	$(PYTHON) -m src.data.download_data

inspect:
	$(PYTHON) -m src.data.inspect_data

preprocess:
	$(PYTHON) -m src.data.preprocess

test:
	$(PYTHON) -m pytest tests/ -v

build:
	$(PYTHON) scripts/run.py build

dev:
	$(PYTHON) scripts/run.py dev

prod:
	$(PYTHON) scripts/run.py prod
