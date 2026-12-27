# LR model — Handwriting Language Identification

Lekki, szybki model **trenowany w 100% od zera (bez modeli pretrained)** do rozpoznawania języka z pojedynczych linii pisma odręcznego (21 języków zamkniętych + 3 języki held-out few-shot: `nl`, `uk`, `th`, łącznie 8 alfabetów).

## Architektury (od zera, `src/lr_model/models/line_cnn.py`)

- `LineCNN` (~0.3M) — bazowy 1-D dilated line reader (`v7A`)
- `LineCNNv2` (~1.03M backbone) — 2-kanałowe cechy niezależne od koloru papieru/skanera (luminancja + local high-pass), `GroupNorm`, `SEDilated1d`, Attentive Statistics Pooling (`v7B–v10A`)
- `LineCRNN` (~1.17M backbone) — `LineCNNv2` + 2-warstwowy `BiGRU` na sekwencji `T = W/4` (`v10B`)
- `LineResCRNN` (~2.8M backbone) — głęboki 2-D Residual OCR stem + 2-warstwowy `BiGRU` + odporna normalizacja L1 (odporna na kropki tonera/szum) + pomocnicza 2-warstwowa głowica CTC (`v11`)

Wszystkie modele pracują na stałym wejściu `48×768` w ramach `MetricNet` (embedding L2 + prototypy kosinusowe + cross-source SupCon + DANN source adversary + pomocnicze CTC odrzucane przy inferencji).

## Pipeline i komendy

```bash
# 1. Audyt wycieków i budowa splitów (zero nakładania stron i źródeł holdout)
PYTHONPATH=src python -m lr_model.data.lines_splits --out data/lines_v2/splits_v6
PYTHONPATH=src python scripts/leak_audit.py --splits-dir data/lines_v2/splits_v6 --skip-md5

# 2. Pre-render syntetyków na dysk (337 fontów z data/fonts_v3, 8k linii/język)
PYTHONPATH=src python scripts/fetch_fonts.py --out data/fonts_v3 --per-latin 140 --per 30
PYTHONPATH=src python scripts/build_synth_v3.py --per-lang 8000 --workers 32

# 3. Trening (np. v11)
PYTHONPATH=src python -m lr_model.train.train_metric --config configs/v11_line_rescrnn.yaml

# 4. Ewaluacja na zamrożonym benchmarku data/eval_v3 (clean / train_aug / unseen)
PYTHONPATH=src python scripts/eval_frozen.py --run experiments/v11_line_rescrnn --eval data/eval_v3

# 5. Zestawienie wszystkich generacji (tabela Markdown do sprawozdania)
PYTHONPATH=src python scripts/summarize_runs.py

# 6. Testy i lint
PYTHONPATH=src pytest -q
ruff check src/ tests/
```

## Struktura repozytorium

```
configs/             # Aktywne konfiguracje czystej drabinki v7A -> v11 (stare w configs/archive/)
scripts/             # Pipeline danych, leak audit, eval_frozen, summarize_runs (stare w scripts/archive/)
src/lr_model/
  augment/           # distort (resolution-aware), bgswap, mix, synth_lines
  data/              # lines, lines_splits, dataset, preprocess
  models/            # line_cnn (LineCNN/v2/CRNN/ResCRNN), metric, build
  train/             # train_metric (ArcFace/SupCon/DANN/CTC/EMA), train
  eval/              # evaluate, unseen, unseen_aug
tests/               # Testy jednostkowe modeli, splitów, augmentacji i separacji unseen_aug
docs/                # Dokumentacja i raporty
```

Dane (`data/`), checkpointy (`experiments/`) i logi (`logs/`) nie są trzymane w gicie.
