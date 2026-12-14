.PHONY: install install-full test lint benchmark gate serve docker-up docker-down

install:
	pip install -r requirements.txt

install-full:
	pip install -r requirements-full.txt

lint:
	flake8 src tests --max-line-length=120

test:
	pytest --cov=src --cov-report=term-missing

benchmark:
	python -m src.cli benchmark --output-dir results --chart-path docs/benchmark_chart.svg

gate:
	python -m src.cli gate --thresholds configs/eval_thresholds.yaml

serve:
	uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload

docker-up:
	docker compose up --build -d

docker-down:
	docker compose down
