# Line reader and held-out languages

A simple CNN that reads a whole handwritten line, trained with metric learning on
17 languages, with three more languages (nl, uk, th) held out to test whether the
embedding generalises to languages it never saw.

## Results (v3, best checkpoint)

| eval set | lines | accuracy | balanced accuracy | macro-F1 |
|---|---|---|---|---|
| test: lines of the training sources | 22,773 | 0.977 | 0.974 | 0.970 |
| holdout: whole sources never used in training | 15,706 | 0.625 | 0.636 | 0.622 |
| real handwriting: test + holdout | 38,479 | 0.833 | 0.896 | 0.830 |
| synthetic lines never trained on | 4,991 | 0.916 | 0.918 | 0.918 |

Held-out languages, 3-way with 5 labelled examples per language: 0.87 (chance 0.33).

The test split shares sources, and very likely writers, with training: line
sources are split per line image and carry no writer ids. Read the holdout and
the held-out languages as the honest measures. Full tables per language:
[eval_report_v3.md](eval_report_v3.md); figures: [img/plots](img/plots).

| run | model | data |
|---|---|---|
| v1 | simple CNN (model A conv stack) on lines folded into a 384 px square | line dataset |
| v2 | line reader CNN (`lr_model.models.line_cnn`, 0.3 M parameters) | line dataset |
| v3 | as v2 | line dataset + modern Portuguese (BRESSAY) and real Korean lines |

v1 learns the script but not the language within a script: every Latin and
Cyrillic language collapses to `en`. Reading the line as a sequence (v2) fixes
that. A second Portuguese source (v3) separates pt from es, which v2 confused
because pt only had 16th-19th century pages.

## Pipeline

Every step writes under `data/lines_v2` or `experiments/`; raw downloads stay in
the shared `data/raw/<source>`.

```bash
# 1. line dataset: pages cut into lines (PP-OCRv5 detection), every crop cleaned
uv run python -m lr_model.data.lines --workers 8
# 2. extra sources (download into data/raw/bressay_pt and data/raw/ko_strokes first)
uv run python -m lr_model.data.extra_sources
# 3. synthetic lines for every language (fonts in assets/fonts and data/fonts)
uv run python -m lr_model.data.synth --workers 16 --langs ar,da,de,el,en,es,et,fr,he,hi,ja,ko,nl,pt,ru,sv,th,uk,vi,zh
# 4. balanced splits (cap per source and language)
uv run python -m lr_model.data.lines_splits
# 5. train, then evaluate the best and the last checkpoint (test, holdout, unseen languages)
GPU=0 scripts/train_eval.sh configs/v3_line_cnn.yaml
# 6. report: synthetic test set, eval tables, leak audit, latent space, figures
uv run python -m lr_model.data.synth --out /tmp/synth_test --limit 300 --seed 2027 --langs ar,da,de,el,en,es,et,fr,he,hi,ja,ko,pt,ru,sv,vi,zh
uv run python scripts/eval_report.py --run experiments/v3_line_cnn --synthetic /tmp/synth_test
uv run python scripts/leak_audit.py --root data/lines_v2
uv run python scripts/latent_embed.py --run experiments/v3_line_cnn
uv run python scripts/figures.py --runs "v1: simple CNN=experiments/v1_simple_cnn" \
    "v2: line CNN=experiments/v2_line_cnn" "v3: line CNN + new data (pt, ko)=experiments/v3_line_cnn" \
    --leak data/lines_v2/splits/leak_audit.json --out docs/img/plots
```

## What happens to a line

| stage | what | where |
|---|---|---|
| once, at build | fill of polygon masks and neighbouring lines painted over with paper, crop trimmed to the ink, height 96 px | `lr_model.data.lines.clean_crop` |
| every sample | stroke width, slant and stretch, elastic wobble (p = 0.7) | `lr_model.augment.distort` |
| every sample | the line at 48 px height, a 768 px window | `lr_model.data.preprocess.line_canvas` |
| every sample | ink onto a background from any source, random ink colour (p = 0.5) | `lr_model.augment.bgswap` |
| every sample | rotation, contrast, greyscale, blur, polarity | `lr_model.data.dataset.augment_uint8` |

Batches hold every trained language equally often (17 languages x 8 lines) and
rotate through each language's sources, synthetic lines being one source.

## Known gaps

- 10 of the 30 target languages (pl, it, cs, sk, hu, ro, tr, fi, lt, bg) have no real handwriting yet.
- el and ja are almost only synthetic (about 180 and 60 real lines).
- 18th-century Danish (da_diem) is read as Portuguese: 0.04 on the holdout.
- Test and validation should be split by writer or source, not by line, to be comparable with the holdout.
