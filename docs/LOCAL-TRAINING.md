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

## gpu-hub, handwriting-only run (2026-12-02, 3× RTX A6000 shared)

Data: only the handwriting sources of P0 (23 downloaded, 183 660 rows), after
the label-hygiene pass in `build_manifest` (see `clean_rows`):
`hi_lines` 1931 English lines relabelled `hi`→`en`, `pl_pages` dropped
(ru/lt/pl parish registers), 735 transcriptions without letters and 28 with a
script foreign to the label dropped. 16 languages remain (pl and 13 others have
no handwriting source). Splits: `--max-per-lang-train 20000
--holdout-sources da_diem,vi_lines,ivrit_ai_he,indic_hw_wild_hi`. That gives
train 135 850, val 8 327, test 16 644 and holdout 16 226 rows.

**Holdout** = four whole sources the model never saw, for languages it did
see via another source (da←aarhus_da, vi←viet_htr_vi, he←he_chars,
hi←hi_lines). It is the only cross-source language-ID number here: in-source
test is ~99.9 % for every model and mostly measures dataset identity.

| | A `baseline_cnn` (30 ep) | B `hgnetv2_b4` (15 ep) | C `mobilevit_v2` (15 ep) |
|---|---|---|---|
| wall time | 37 min | ~1.5 h | ~3.5 h (shared GPU) |
| val macro-F1 | 0.994 | 0.997 | 0.997 |
| in-source test acc / macro-F1 | 0.998 / 0.991 | 1.000 / 0.996 | 0.999 / 0.996 |
| holdout recall `vi_lines` (n 7028) | 0.737 | **0.953** | 0.895 |
| holdout recall `da_diem` (n 975) | 0.169 | 0.140 | 0.177 |
| holdout recall `indic_hw_wild_hi` (n 8000) | 0.036 | 0.021 | 0.001 |
| holdout recall `ivrit_ai_he` (n 223) | 0.005 | 0.018 | 0.018 |
| **balanced holdout acc** (mean of the 4) | 0.237 | **0.283** | 0.248 |

Chance = 1/16 = 0.0625 (always-majority `ja` = 0 on holdout). Holdout
macro-F1 is not reported because `compute_metrics` averages over every
class in `y_true ∪ y_pred`, so zero-support predicted classes drag it to ~0.07.

What the models learned (hgnet holdout predictions):

- `indic_hw_wild_hi` → vi 5641, de 1070, he 530, hi 169; `ivrit_ai_he` →
  vi 132, th 66, he 4. **"vi" = "short handwritten line on a light
  background"** (the `viet_htr_vi` look). The models never saw Devanagari or
  Hebrew handwriting: `hi_lines` is *printed white-on-black* text and
  `he_chars` are isolated letters. So hi/he holdout are format-transfer tests
  and fail, below chance.
- `da_diem` (17th-c. pages) → uk 524, ru 312, da 136: "a whole handwritten
  page" = the `hwr200_ru` / `rukopys_uk` look; at 384 px page text is
  illegible.
- vi transfers well: both vi sources are modern handwritten lines.

Known caveats: `el_lines` is printed (only Greek source); `kmnist_ja` is 28×28
kuzushiji characters (only Japanese source); ko has 62 rows. The holdout was
looked at once, to motivate the format-mixing augmentation round below.

### Round 2: format-mixing augmentation (`scripts/run_format_aug.py`)

45 457 derived train-only rows (`source=augmented_format`, parents only from
`train.jsonl`, `parent_id` recorded). Every language got word crops (1.5–4×
line height) and glyph crops (~1× height) from its lines, and/or
native-resolution blocks from its pages. he/ja got lines composed from their
isolated characters, with a 30 % low-res variant. The online augmentation
also inverts polarity (p = 0.2) for all languages, against the white-on-black
`hi_lines` cue. Checked before training: the val/test/holdout id sets are
identical to round 1, and 0 augmented rows have an eval parent.

| holdout recall | A r1 | A r2 | B r1 | B r2 |
|---|---|---|---|---|
| `vi_lines` | 0.737 | 0.444 | 0.953 | 0.875 |
| `da_diem` | 0.169 | 0.032 | 0.140 | **0.211** |
| `indic_hw_wild_hi` | 0.036 | 0.004 | 0.021 | 0.046 |
| `ivrit_ai_he` | 0.005 | 0.049 | 0.018 | 0.045 |
| balanced holdout acc | 0.237 | 0.132 | 0.283 | **0.294** |
| in-source test acc | 0.998 | 0.997 | 1.000 | 1.000 |

- **B (hgnetv2_b4)** improves slightly overall: da 0.14→0.21, and hi/he
  double but stay **below chance** (0.0625). vi drops 0.95→0.88, with vi lines
  now partly read as en.
- **A (0.2 M-param CNN)** regresses. Once Latin-script lines are cut into
  word/glyph crops it cannot separate vi from en.
- hi/he holdout predictions still go to `vi`, i.e. "modern handwritten line on
  light paper". Changing formats cannot fix this. The data simply has no
  handwritten Devanagari line (`hi_lines` is printed) and no handwritten
  Hebrew line (`he_chars` are isolated letters). Getting real cross-source hi/he
  needs such data, e.g. IIIT-INDIC-HW-WORDS (form) for hi, or moving
  `ivrit_ai_he` into train once a second Hebrew line source exists.
- Stopped after this one round, as fixed beforehand, so the holdout does not
  become a dev set.

**Bottom line.** All models are far above chance in-source. Cross-source, B
beats chance overall (balanced 0.29 vs 0.0625) and clearly so for vi and da.
It is at or below chance for hi and he, whose test sources come in a format
the training data never shows. Use `experiments/hgnetv2_b4_fmt` (or `_hw`, which
is equal within noise) and read any number from in-source test as dataset
identification, not language ID.
