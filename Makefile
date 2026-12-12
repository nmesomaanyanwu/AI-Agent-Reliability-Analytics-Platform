.PHONY: test eval serve demo generate-data install lint benchmark etl-init ingest ingest-full market-benchmark market-stats

install:
	pip install -e ".[dev]"

test:
	python3 -m pytest tests/ -v --tb=short

eval:
	python3 -m eval.harness

demo:
	python3 demo.py

serve:
	uvicorn api.app:app --host 0.0.0.0 --port 8000 --reload

dashboard:
	streamlit run dashboard/app.py

generate-data:
	python3 -m data.generate_data

lint:
	ruff check src/ tools/ validator/ rag/ guard/ eval/ api/ dashboard/ telemetry/ etl/ tests/

benchmark:
	python3 -m etl.benchmark --runs 1000 --tools 3

etl-init:
	python3 -c "from etl.loader import init_schema; init_schema()"

ingest:
	python3 -m market_data ingest --universe minimal --start 2020-01-01

ingest-full:
	python3 -m market_data ingest --universe full --start 2000-01-01

market-benchmark:
	python3 -m market_data benchmark

market-stats:
	python3 -m market_data stats
