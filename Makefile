.PHONY: download inspect preprocess eda test build clean dev prod

PYTHON ?= .venv/Scripts/python.exe

download:
	$(PYTHON) -m src.data.download_data

inspect:
	$(PYTHON) -m src.data.inspect_data

preprocess:
	$(PYTHON) -m src.data.preprocess

eda:
	$(PYTHON) -m src.data.eda

test:
	$(PYTHON) -m pytest tests/ -v

build:
	$(PYTHON) scripts/run.py build

clean:
	$(PYTHON) scripts/run.py clean

dev:
	$(PYTHON) scripts/run.py dev

prod:
	$(PYTHON) scripts/run.py prod
