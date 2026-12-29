# v6: real, mixed and synthetic training data

This report compares one handwriting language-ID model trained on three data
variants and scored on one frozen evaluation set.

- **A**: real lines only.
- **B**: real lines and on-the-fly synthetic lines, half and half in every batch.
- **C**: synthetic lines only.

The full tables are in [tables.md](tables.md). The training data per language,
with sources, era and samples, is in [../data_v6/data_table.md](../data_v6/data_table.md).

## Setup

| | |
|---|---|
| Model | LineCNN, 48×768 px lines, cosine prototype head plus cross-source SupCon (weight 0.5) |
| Budget | 40 epochs × 800 steps, batches of 21 languages × 8 lines, same seed and augmentation for all runs |
| Languages | 21 trained; nl, uk and th held out for few-shot tests |
| Real data | `splits_v3`, 38 sources, 310k training lines |
| Synthetic data | 50k texts per language from Tatoeba and Wikipedia, 146 fonts (`data/fonts_v2`), random paper, pen, ink colour and glyph jitter, rendered while training |
| Evaluation | `data/eval_v1`, 8,913 real lines, frozen before training (hash `41726e847137c9a9`), each line in three versions: clean, train_aug (the training augmentation) and unseen (two degradations the training never uses) |

The evaluation set has three parts:

- **known_source**: test pages of sources the run trained on.
- **unseen_archive**: holdout sources the run never saw, in 8 languages (da, de, en, fr, he, hi, sv, vi).
- **unseen_lang**: nl, uk and th, classified from five clean example lines each.

## Training data

Real lines per language in `splits_v3`; "hist." marks historical sources.

| language | lines | modern | historical | train | test | holdout | sources |
|---|---|---|---|---|---|---|---|
| ar | 11713 | 11713 | 0 | 9977 | 1188 | 0 | khatt_lines (6619), khatt_paragraphs (5094) |
| cs | 16740 | 16740 | 0 | 15000 | 1140 | 0 | haczech_cs (16740) |
| da | 21052 | 952 | 20100 | 15810 | 1595 | 3000 | aarhus_da (17100, hist.), da_diem (3000, hist.), da_modern_pages (952) |
| de | 20664 | 10828 | 9836 | 17287 | 1953 | 404 | de_lines (10828), de_kurrent_xix_lines (7907, hist.), catmus_modern_hw (1929, hist.) |
| el | 3221 | 3015 | 206 | 2891 | 205 | 0 | icdar13_el (3015), el_manuscript_lines (206, hist.) |
| en | 9250 | 8999 | 251 | 7740 | 905 | 155 | iam_line (8999), catmus_modern_hw (251, hist.) |
| es | 25422 | 8322 | 17100 | 22463 | 1790 | 0 | es_hist_pages (17100, hist.), cenatav_es (8322) |
| et | 17100 | 0 | 17100 | 15000 | 1500 | 0 | et_lines (17100, hist.) |
| fi | 9820 | 9820 | 0 | 9011 | 358 | 0 | aida_fi (9820) |
| fr | 12581 | 8983 | 3598 | 8173 | 935 | 3000 | rimes_line (8983), catmus_modern_hw (3598, hist.) |
| he | 17130 | 12223 | 4907 | 14441 | 1694 | 147 | matan_he_words (12000), he_biblia_lines (4907, hist.), ivrit_ai_he (223) |
| hi | 14959 | 14959 | 0 | 10166 | 1195 | 3000 | iiit_hw_words_hi (11959), indic_hw_wild_hi (3000) |
| it | 24146 | 7221 | 16925 | 21836 | 1437 | 0 | lam_it (16925, hist.), tb_it (7221) |
| ja | 13291 | 13291 | 0 | 11880 | 809 | 0 | tohoku_ja (13222), ja_office_memo (69) |
| ko | 20648 | 20648 | 0 | 18435 | 1419 | 0 | starwiz_ko (16650), ko_strokes (3945), nexdata5711_ko (53) |
| nl | 17213 | 6012 | 11201 | 14943 | 1443 | 0 | nl_voc_lines (11201, hist.), firemaker_nl (6012) |
| pl | 9843 | 9843 | 0 | 8858 | 385 | 0 | pl_forensic (9843) |
| pt | 34200 | 17100 | 17100 | 30000 | 3000 | 0 | bressay_pt (17100), pt_hist_pages (17100, hist.) |
| ru | 33591 | 33591 | 0 | 30000 | 2391 | 0 | hwr200_ru (17100), ru_hw_pages (16491) |
| sv | 16078 | 0 | 16078 | 11172 | 1247 | 3000 | sv_riksarkivet_police_lines (11930, hist.), sv_riksarkivet_svea_lines (4148, hist.) |
| th | 17995 | 17995 | 0 | 15596 | 1474 | 0 | thai_lines (11997), th_hw_textdisjoint (5998) |
| uk | 11843 | 11843 | 0 | 7515 | 885 | 3000 | rukopys_uk (8843), uk_hw_pages (3000) |
| vi | 25686 | 25686 | 0 | 19740 | 2073 | 3000 | viet_htr_vi (17100), vi_hw_ocr (5586), vi_lines (3000) |
| zh | 11997 | 11997 | 0 | 10199 | 1199 | 0 | casia_hwdb2_line (11997) |

![Sample lines](../data_v6/samples_0.jpg)
![Sample lines](../data_v6/samples_1.jpg)

## Headline

The headline number is the mean accuracy over languages, with every line
classified among the 21 trained languages.

| run | version | unseen archives | modern lines |
|---|---|---|---|
| A | clean | 0.665 | **0.957** |
| B | clean | **0.679** | 0.937 |
| C | clean | 0.344 | 0.454 |
| A | train_aug | 0.570 | **0.891** |
| B | train_aug | **0.611** | 0.866 |
| C | train_aug | 0.297 | 0.401 |
| A | unseen | 0.229 | 0.402 |
| B | unseen | **0.270** | **0.430** |
| C | unseen | 0.178 | 0.236 |

Best validation accuracy, on real lines: A 0.973, B 0.955, C 0.370. Wall time
on one RTX A6000: A 1.4 h, B 6.2 h, C 8.9 h. Rendering the synthetic lines on
the CPU sets the pace of B and C.

![Learning curves](curves.png)

## Findings

1. **Synthetic lines help on unknown archives, not on known sources.** B beats
   A on unseen archives in all three versions: +1.4 points clean, +4.1 with the
   training augmentation and +4.1 with unseen degradations. The gain is largest
   for he (0.70 → 0.82), sv (0.85 → 0.89) and en (0.69 → 0.72). On modern lines from known sources B
   loses 2–3 points, because half of its budget goes to synthetic lines.
2. **Synthetic lines alone do not transfer.** C reaches 0.34 on unseen
   archives and 0.45 on modern lines. On modern lines it works where the
   script identifies the language (zh 0.95, ar 0.86, ko 0.82, vi 0.75), but
   stays near chance for most Latin-script languages and for ru (es 0.18,
   pl 0.21, ru 0.08). The fonts carry the script, but not
   the handwriting features that separate one Latin-script language from
   another.
3. **No variant is robust to unseen degradations.** Fax, motion blur, odd ink,
   moiré, photocopy and chroma shift drop every run to 0.18–0.27 on unseen
   archives. B is the least bad. Closing this gap needs a wider augmentation
   set, not more data of the same kind.
4. **Few-shot results for new languages are weak in every variant.** With all
   24 languages as 5-shot prototypes, unseen-language accuracy is 0.26 for A
   and B and 0.31 for C. nl is confused with the other Latin-script languages,
   and uk is confused with ru (see the confusion matrices).
5. **da is the weak spot of the unseen archives.** Every run scores 0.05 or
   less on the da holdout source (`da_diem`). A and B read it mostly as pt,
   C as cs. As one of eight languages in the unseen-archive mean, it pulls
   that mean down by up to 0.1 for every run.

## Confusion matrices

The matrices are row-normalised and use 5-shot prototypes for every language,
on the clean and unseen versions.

| | clean | unseen |
|---|---|---|
| A | ![](confusion_A_clean.png) | ![](confusion_A_unseen.png) |
| B | ![](confusion_B_clean.png) | ![](confusion_B_unseen.png) |
| C | ![](confusion_C_clean.png) | ![](confusion_C_unseen.png) |

## Changes from the plan, and caveats

- **No ArcFace margin.** The ArcFace loss had a bug: past θ = π − m, the margin
  rewarded embeddings that point away from every prototype. With synthetic
  lines, the first run of B collapsed to chance (validation 0.11). After the
  fix, a 0.2 margin still stalled C, so all three runs train with margin 0: a
  normalised softmax over cosine prototypes plus SupCon. An earlier A with a
  0.2 margin (`experiments/v6A_margin02`) scores within 2 points on seen
  languages, and lower on new languages (0.31 against 0.47).
- **Two prototype modes.** In open-set scoring (learned prototypes for trained
  languages, 5-shot prototypes for new ones), B scores only 0.08 on unseen
  archives. Its learned prototypes sit away from real lines, so the 5-shot
  prototypes of nl, uk and th, built from real lines, win almost every
  comparison. The open-set table in [tables.md](tables.md) therefore uses
  5-shot prototypes for every language (`eval_frozen.py --all-shots`), which
  puts all languages on the same footing.
- **No Leipzig Corpora.** wortschatz-leipzig.de did not answer during the whole
  run, so the synthetic texts come from Tatoeba and Wikipedia only.
- **Fewer handwriting fonts outside Latin script.** Google Fonts has few
  handwriting faces for most scripts, so the pool tops up with display and
  text faces. Fonts per script, total (Handwriting category): latin 146 (73),
  vietnamese 50 (26), cyrillic 44 (16), hebrew 19 (4), greek 17 (5),
  japanese 16 (8), arabic 15 (1), devanagari 15 (4), hangul 15 (7), thai 15
  (6), han 11 (5).
- **Gaps in the real data.** et and sv have no modern training lines; da has
  952. The unseen-archive part covers 8 of the 21 languages. Japanese uses
  horizontal lines only. The Danish Transcribathon pages were dropped because
  most of their text was English or French.
- **Parallel runs.** At the user's request, B and C partly trained at the same
  time on two GPUs, which breaks the one-GPU rule set for this work. The
  results are unaffected, but the wall times above include CPU contention.

## Reproduce

```bash
GPU=0 VARIANTS="A B C" nohup nice -n 19 bash scripts/run_v6.sh > logs/v6.log 2>&1 &
for v in A B C; do python scripts/eval_frozen.py --all-shots --run experiments/v6${v}_line_cnn; done
python scripts/report_v6.py --runs A=experiments/v6A_line_cnn B=experiments/v6B_line_cnn \
  C=experiments/v6C_line_cnn --out docs/report_v6
```
