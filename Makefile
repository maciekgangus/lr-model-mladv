.PHONY: setup setup-ml lint format clean data splits corpora augment cache train train-hgnet train-mobilevit smoke eval serve

setup:
	uv sync --extra dev

setup-ml:
	uv sync --extra dev --extra ml --extra serve

lint:
	uv run ruff check download.py scripts src
	uv run ruff format --check download.py scripts src

format:
	uv run ruff format download.py scripts src
	uv run ruff check --fix download.py scripts src

data:
	uv run python -m lr_model.data.build_manifest

splits:
	uv run python -m lr_model.data.splits --max-per-lang-train 20000

cache:
	uv run python -m lr_model.data.cache --config configs/example.yaml

corpora:
	uv run python -m lr_model.augment.sentences --download

augment: data/corpora/sentences.jsonl
	uv run python scripts/run_augmentation.py --detector paddledet --inpainter telea --limit-per-lang 500

data/corpora/sentences.jsonl:
	uv run python -m lr_model.augment.sentences --download

train:
	uv run python -m lr_model.train.train --config configs/example.yaml

train-hgnet:
	uv run python -m lr_model.train.train --config configs/hgnetv2.yaml

train-mobilevit:
	uv run python -m lr_model.train.train --config configs/mobilevit.yaml

smoke:
	uv run python -m lr_model.train.train --config configs/example.yaml --smoke

eval:
	uv run python -m lr_model.eval.evaluate

serve:
	uv run uvicorn --factory lr_model.api.app:create_app_from_env --port 8000

clean:
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf .pytest_cache .ruff_cache .mypy_cache dist build *.egg-info
