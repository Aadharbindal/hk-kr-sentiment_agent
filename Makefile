setup:
	python -m pip install -r requirements.txt

demo:  ## full pipeline on synthetic data, no API keys
	python -m sentiment_agent.run_pipeline --demo

replay:  ## rerun on the data saved by the last live run (no keys, no credits)
	python -m sentiment_agent.run_pipeline --replay

run:  ## live pipeline: Apify + Exa + Yahoo, lexicon sentiment
	python -m sentiment_agent.run_pipeline

run-nli:  ## live pipeline with hybrid sentiment (lexicon + free multilingual model)
	pip install torch --index-url https://download.pytorch.org/whl/cpu && pip install -r requirements-nli.txt
	python -m sentiment_agent.run_pipeline --scorer auto

run-llm:  ## live pipeline with LLM sentiment
	python -m sentiment_agent.run_pipeline --scorer llm

test:
	python -m pytest -q

lint:
	ruff check . && ruff format --check .

format:
	ruff check --fix . && ruff format .

check: lint test

.PHONY: setup demo replay run run-nli run-llm test lint format check
