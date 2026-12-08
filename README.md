# LR model

Rozpoznawanie języka (30 języków) z obrazów tekstu: pismo odręczne i scene text.

## Quickstart

```bash
make setup-ml        # uv sync + torch / timm / fastapi / paddle
uv run --with huggingface_hub --with datasets python download.py   # dane (72+ GB; --list, --only, --budget-gb)
make data            # manifest -> data/processed/manifest.jsonl
make augment         # (opcjonalnie) augmentacja inpaintingowa, tylko train
make splits          # train/val/test per źródło i strona (bez leakage)
make cache           # resize obrazów do 384 px
make train           # baseline CNN (configs/example.yaml)
make train-hgnet     # PP-HGNetV2-B4
make train-mobilevit # MobileViTv2
make eval            # macro-F1, per-language F1, confusion.png
make serve           # demo API (MODEL_DIR=experiments/<run>)
```

Modele metric-learning:

```bash
uv run python -m lr_model.train.train_metric --config configs/metric_donut.yaml
```

## Struktura

```
configs/        # YAML-e eksperymentów
scripts/        # pobieranie danych, augmentacje, raport holdout
src/lr_model/   # data, augment, models, train, eval, api
assets/fonts/   # fonty do renderu (OFL)
```

Dane nie są w repo. Wyniki i czasy treningu: [docs/LOCAL-TRAINING.md](docs/LOCAL-TRAINING.md).
Model czytający całe linie i ocena na niewidzianych językach: [docs/LINE-MODEL.md](docs/LINE-MODEL.md).
