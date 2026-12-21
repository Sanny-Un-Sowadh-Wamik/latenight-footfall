export UV_PROJECT_ENVIRONMENT ?= $(HOME)/.venvs/p04-latenight-footfall
export PYTHONPATH := src
PY := uv run python
.PHONY: setup fetch exposure report test lint typecheck
setup:
	uv sync
fetch:  ## footfall + sensors (copy from P02 if present) and weather
	@test -f data/ped_hourly.csv || (cd ../p02-licence-dashboard && make fetch && cp data/sensors.csv data/ped_hourly.csv ../p04-latenight-footfall/data/)
	$(PY) -c "from latenight import weather; weather.fetch()"
exposure:
	$(PY) -m latenight.exposure
report:  ## everything: analysis, forecasts, figures, report.html/pdf, README table
	$(PY) -m latenight.run_all
test:
	uv run pytest -q
lint:
	uv run ruff check src tests && uv run ruff format --check src tests
typecheck:
	uv run mypy src
