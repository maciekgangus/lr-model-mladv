# Trening lokalny (RTX 5070 Ti 16 GB, Ryzen 7 7800X3D, 64 GB RAM)

## Kolejność

```bash
make setup-ml                     # torch cu13 (sm_120 OK), timm, fastapi
uv run --with huggingface_hub --with datasets python download.py          # P0 (~73 GB)
HF_TOKEN=$(cat ~/.cache/huggingface/token) \
  uv run --with huggingface_hub --with datasets python download.py --only ivrit_ai_he,viet_htr_vi
make data                         # manifest
make splits                       # split per źródło/stronie, cap 20k / język
make cache                        # jednorazowy resize -> data/processed/cache/s384
make smoke                        # 1 epoka na 512 próbkach — test całego toru
make train                        # model A: baseline CNN (30 epok)
make train-hgnet                  # model B: PP-HGNetV2-B4 (15 epok)
make train-mobilevit              # model C: MobileViTv2 (15 epok)
make eval                         # test: macro-F1, per-język, per-źródło, confusion
MODEL_DIR=experiments/hgnetv2_b4 make serve   # POST /predict
```

Augmentacja inpaintingowa (`make augment`) przed `make splits` — wiersze
`source=augmented` trafiają wyłącznie do train.

## Przepustowość (zmierzone `make bench` + krótkie runy, 384 px, bf16)

| model | parametry | GPU sam (syntetyczne) | end-to-end (cache + augment) | VRAM |
|---|---|---|---|---|
| baseline_cnn (bs 128) | 0.2 M | ~4850 img/s | ~2000 img/s (limit: loader) | 2.1 GB |
| hgnetv2_b4 (bs 64) | 17.8 M | ~560 img/s | ~350–550 img/s | 8.1 GB |
| mobilevit (bs 64) | 4.4 M | ~370 img/s | ~300–370 img/s | 12.9 GB |

Dane: bez cache ~9 ms/wiersz/rdzeń (dekodowanie oryginału) ≈ 1300 wierszy/s na
12 procesach; z cache ~1.2 ms ≈ 8700 wierszy/s — dlatego `make cache`.

## Estymata czasu (N_train ≈ 200 k po capie 20 k / język)

| etap | czas |
|---|---|
| `make cache` (≈300 k wierszy, strony wolniejsze niż linie) | ~5–15 min, raz |
| model A, 30 epok × ~1.7 min | **~1 h** |
| model B, 15 epok × ~6–9.5 min | **~1.5–2.5 h** |
| model C, 15 epok × ~9–11 min | **~2.5 h** |
| ewaluacja testu (~85 k wierszy) | ~1–3 min / model |

Liczby z linii odręcznych (pierwsze pobrane źródła); dla stron (docatlas,
synthdog, HWR200) koszt jest tylko w jednorazowym cache — trening czyta już
384-px JPEG-i, więc estymata epok się nie zmienia.


## Uwaga: val ≠ prawdziwa skuteczność

Większość źródeł jest jednojęzyczna, a val to wycinek tych samych źródeł —
model może rozpoznawać *zbiór* (skaner, tło, styl), a nie język. Patrz na
`per_source_acc` w `eval_test.md`: liczą się wielojęzyczne źródła (docatlas,
synthdog) i zbiory in-the-wild (test-only), nie samo val macro-F1.

## Measured results (RTX 5070 Ti, 260k train rows, 384 px)

| | A `baseline_cnn` (30 ep) | B `hgnetv2_b4` (15 ep) |
|---|---|---|
| wall time | 58 min | ~2.3 h (~570 img/s alone) |
| val macro-F1 / acc | 0.812 / 0.914 | 0.980 / 0.990 |
| test macro-F1 / acc (all) | 0.620 / 0.320 | 0.753 / 0.350 |
| synthdog (multilingual, same style) | 0.756 | 0.972 |
| docatlas (multilingual) | 0.746 | 0.949 |
| single-source-per-language sets | 0.97–1.00 | 0.99–1.00 |
| in-the-wild scene text (hiertext, icdar2015, cocotext, total_text, evarest) | ~0.00 | ~0.00–0.02 |

The single-source numbers mostly measure dataset identification (see the
shortcut caveat above). Multilingual sources are the honest language-ID metric.
In-the-wild scene sets are test-only by design and fail completely, so some of
them need to go into training before the model is usable on photos.
