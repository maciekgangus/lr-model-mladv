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

**Baselines on this holdout.** 1/16 is too generous a reference: a constant
"always `vi`" predictor gets balanced acc **0.25** (it is right on all 7028
vi rows) and {da, hi, he, vi} macro-F1 **0.151** (vi F1 0.60, others 0).
Measured with these, from `eval_holdout.json`:

| | A r1 | A r2 | B r1 | B r2 | C r1 | always-vi |
|---|---|---|---|---|---|---|
| balanced holdout acc | 0.237 | 0.132 | 0.283 | **0.294** | 0.248 | 0.25 |
| macro-F1 over {da, hi, he, vi} | 0.243 | 0.127 | 0.246 | **0.287** | 0.243 | 0.151 |
| `vi` precision | 0.52 | 0.33 | 0.54 | 0.55 | 0.50 | 0.43 |

`vi` precision of ~0.55 shows `vi` working as a catch-all: hi/he handwriting
lands there. The cleanest cross-source evidence is `da_diem`: B r2 predicts
`da` for 206 of 975 pages against ~61 expected by chance, with no catch-all
involved.

**Bottom line.**
- In-source, every model is far above chance (~99.9 % test acc), but that
  number mostly identifies the dataset.
- Cross-source, the gain is modest. B r2 is the best model (macro-F1₄ 0.287
  vs 0.151 for always-vi), driven by da and by vi recall, with vi partly
  inflated by the catch-all.
- hi/he fail because training has no handwritten Devanagari and no
  handwritten Hebrew line.
- Use `experiments/hgnetv2_b4_fmt`.
- C round 2 (`mobilevit_v2_fmt`) was still training when this was written.
  Its reports land in `experiments/mobilevit_v2_fmt/eval_{test,holdout}.md`.

### Round 3: synthetic handwriting lines (`scripts/run_synth_lines.py`)

Tatoeba sentences rendered with handwriting fonts on random paper, 3000 per
language, train-only. **No gain**: B r3 balanced 0.266 / mF1₄ 0.241, and
baseline r3 0.283 / 0.255. hi/he still land in `vi`. The model separates
renders from real ink, so the rows are disabled
(`data/processed/rows_disabled/augmented_synth.jsonl`).

### Round 4: real hi/he handwriting + metric learning

New real sources: `iiit_hw_words_hi` (IIIT-INDIC-HW-WORDS Devanagari, 12 k) and
`matan_he_words` (12 k Hebrew words). Format aug was regenerated, synth was
off, and the holdout is the same as in round 1. Leak check: no augmented row
has an eval parent.

The metric models (`lr_model.models.metric`, `lr_model.train.train_metric`)
work as follows:
- **Classifier:** an L2-normalised 128-d embedding, with ArcFace cosine
  prototypes (margin 0.2) as the classifier.
- **Contrastive loss:** a supervised-contrastive term whose positives are
  *the same language from a different source*.
- **Batches:** P languages × K samples, round-robin over sources.
- **Backbones:** `hgnetv2_b4` (ImageNet) or the **Donut Swin encoder**, which
  is OCR-pretrained.

| holdout recall | da | hi | he | vi | balanced | mF1₄ |
|---|---|---|---|---|---|---|
| B r2 (prev. best) | 0.211 | 0.046 | 0.045 | 0.875 | 0.294 | 0.287 |
| baseline_cnn r4 | 0.002 | 0.029 | 0.045 | 0.566 | 0.160 | 0.147 |
| hgnetv2_b4 r4 | 0.190 | 0.160 | 0.045 | 0.850 | 0.311 | 0.322 |
| metric_hgnetv2 (r4 data) | 0.012 | 0.201 | 0.022 | 0.840 | 0.269 | 0.263 |
| **metric_donut (r4 data)** | **0.348** | **0.338** | **0.117** | **0.986** | **0.447** | **0.500** |
| chance / always-vi | 0.0625 | 0.0625 | 0.0625 | — | 0.25 | 0.151 |

- **Real data:** real handwritten Devanagari lifts hi from ~0.05 to 0.16–0.20
  on both hgnet heads.
- **Donut:** the OCR-pretrained encoder is the first model with every holdout
  language above chance, including he.
- **Caveat on Donut's `eval_test.json`:** it was evaluated after the round-5
  re-split, so its test file contains sources and languages it never saw.
  Its in-source accuracy on its own sources is ≈0.99. Only its holdout numbers
  are comparable.

### Round 5: deep dataset search, duplicate sources removed

The sweep covered HF (native-language queries plus archive organisations),
the HTR-United catalogue and Zenodo. Added:
- **he:** `he_biblia_lines` (ALTO line crops, new `parse_alto_lines`).
- **de:** `de_kurrent_xix_lines`.
- **fr/de/en:** `catmus_modern_hw` (CATMuS/modern, `writing_type=handwritten`).
- **Pages:** `da_modern_pages`, `uk_hw_pages`, `pt_hist_pages`, `es_hist_pages`.
- **vi:** `vi_hw_ocr`.
- **el, ja:** `el_manuscript_lines`, `ja_office_memo`.
- **New languages:** sv (two Riksarkivet sets) and nl (`nl_voc_lines`).

Four downloads were **re-uploads of sources we already had**:
- `ar_khatt_lines` = `khatt_lines`;
- `de_fhswf_lines` = `de_lines`;
- `th_hw_textdisjoint` ⊂ `thai_lines`;
- `ru_hw_pages` contains HWR200 photos (same normalised image hashes and
  dimensions).

They are in `DUPLICATE_SOURCES`. `build_manifest` now raises when two
same-language sources share more than 20 % of their transcriptions. Keeping
them would have leaked images across splits and posed as second sources.

Polish still has no real handwriting source. Also missing: it, cs, sk, hu, ro,
tr, fi, lt, bg.

#### Round 5 results: the new sources made cross-source accuracy worse

Holdout recall per language (same holdout as rounds 1–4):

| Model | da | hi | he | vi | balanced | mF1₄ |
|---|---|---|---|---|---|---|
| metric_donut (r4 data) | 0.348 | 0.338 | 0.117 | 0.986 | **0.447** | **0.500** |
| hgnet r5 | 0.033 | 0.041 | 0.0 | 0.975 | 0.262 | 0.240 |
| metric_hgnet r5 | 0.042 | 0.011 | 0.009 | 0.984 | 0.261 | 0.270 |
| metric_donut r5 | 0.032 | 0.057 | 0.085 | 0.978 | 0.288 | 0.292 |
| metric_donut r5, block | 0.013 | 0.047 | 0.081 | 0.976 | 0.279 | 0.281 |
| metric_hgnet r5, block | 0.043 | 0.004 | 0.004 | 0.988 | 0.260 | 0.252 |
| hgnet r5, block | 0.165 | 0.059 | 0.036 | 0.980 | 0.310 | 0.303 |
| metric_donut, r5 splits, r4 sources (`exclude_sources`) | **0.450** | 0.244 | 0.004 | 0.978 | 0.419 | 0.474 |

- **Main failure:** with the round-5 data, every model sends the Danish holdout
  pages (`da_diem`) to pt. For example, metric_donut r5 does so 940 times out
  of 975.
- **Block mode does not fix it.** `page_mode: block` crops each full page to its
  densest block of text. The Danish crops still go to pt, so the shortcut is
  the look of old handwriting, not the page layout. The prime suspect is
  `pt_hist_pages`: it is the only pt source and it is all historical pages.
- **The new sources cause the drop.** With the same round-5 splits and the 13
  new sources removed, Donut recovers to 0.419 / 0.474. Danish gets 0.45 recall,
  and the errors it still makes go to uk. Hebrew falls to 0.004.
- **The test set no longer tells models apart.** All of them score ≈0.99 on
  their own sources.

**metric_donut (r4 data) stays the reference
model**.

### Round 6: two data errors fixed, wider holdout, background swap

**Errors found:**
- **The hi holdout was Gujarati.** `parse_indic_wild` read every tar shard of
  IIIT-INDIC-HW-WILD in sorted order, so all 8000 "hi" holdout rows came from
  `gujarati.tar`. Every hi holdout number in rounds 1–5 is invalid. The parser
  now keeps only `images/hindi` members named `hin_*`.
- **`hi_lines` is rendered printed text, not handwriting.** It is dropped
  (`NOT_HANDWRITING_SOURCES`).
- **Download parser slowdown:** the disk-usage cache was stamped before the
  scan. On network storage the scan outlasted the 5 s TTL, so every saved image
  rescanned the whole disk. The cache is now stamped after the scan.

**Leak guards added:**
- The manifest drops augmentations whose parent row was dropped.
- `splits` keeps a derived row only if every parent is a train row.
- A leak check verified that the unchanged holdout sources are identical
  to round 1, that the hi holdout is all `hin_*`, and that no image is shared
  between train and the eval splits.

**Wider holdout.** It now covers 9 languages:

| Holdout source | Languages |
|---|---|
| `da_diem` | da |
| `vi_lines` | vi |
| `ivrit_ai_he` | he |
| `indic_hw_wild_hi` (fixed) | hi |
| `catmus_modern_hw` | fr, de, en |
| `sv_riksarkivet_svea_lines` | sv |
| `uk_hw_pages` | uk |

`pt_hist_pages` and `es_hist_pages` are excluded from training.

**Background swap** (`augment/bgswap.py`, `train.bg_swap_p: 0.5`):
- cuts the ink out with a soft mask;
- composites it onto a shared pool of text-free backgrounds from all 29 train
  sources (`scripts/build_bg_pool.py`, 3991 images) or synthetic paper;
- adds photo effects.

#### Results: Donut, 3 seeds per variant

Report: `scripts/holdout_report.py`.

| Variant | balanced (mean ± sd) | mF1 | hi | da | sv | uk |
|---|---|---|---|---|---|---|
| no swap (seeds 42/7/13) | 0.348 ± 0.033 | 0.389 | 0.21 | 0.35 | 0.69 | 0.75 |
| **bg swap** (seeds 42/7/13) | **0.379 ± 0.045** | **0.432** | **0.57** | 0.44 | 0.54 | 0.78 |

**What the swap changes:**
- **hi improves in every seed**, from 0.13–0.28 to 0.53–0.64. Without the swap,
  Hindi phone photos go to he and ja.
- **Overall it gains about +0.03 balanced and +0.04 mF1.** That is
  run-to-run-noise sized. sv gets worse.

**What fails in every variant:**
- **Latin-script languages from an unseen source.** CATMuS fr/de/en score
  0.00–0.09. Most CATMuS lines go to et: `et_lines` is the largest historical
  Latin-script source, so the model learns "archival Latin handwriting = et".
- **he holdout:** 223 lines, ≤0.10.

**Re-evaluation of older checkpoints on the fixed holdout:**
- metric_donut (round-4 data) gets **hi 0.67** but en/fr/de 0.02–0.11.
- Round-5 checkpoints trained on CATMuS, Svea and `uk_hw_pages`, so their
  scores on those sources are contaminated.

**Conclusion.** A pure vision model with one or two sources per language
separates scripts but not same-script languages; to tell those apart it has to
read the words.
