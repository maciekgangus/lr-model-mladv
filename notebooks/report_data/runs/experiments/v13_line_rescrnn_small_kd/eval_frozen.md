# Frozen evaluation: v13_line_rescrnn_small_kd

- eval set: `data/eval_v3` (8918 lines: 7918 seen-language, 1000 held-out)
- closed-set columns use **learned prototypes of the 21 seen languages only**
- few-shot columns average over 50 episodes (5 clean support lines/lang)

| version | unseen_archive (seen) | modern (seen) | known_source (seen) | all_seen | unseen 3-way (xsrc) | gen. all-shots (seen / unseen / H) |
|---|---|---|---|---|---|---|
| clean | 0.621 | 0.944 | 0.956 | 0.909 | 0.880 ± 0.032 | 0.898 / 0.210 / 0.341 |
| train_aug | 0.545 | 0.879 | 0.898 | 0.852 | 0.822 ± 0.028 | 0.832 / 0.212 / 0.338 |
| unseen | 0.463 | 0.747 | 0.754 | 0.712 | 0.732 ± 0.038 | 0.684 / 0.219 / 0.332 |

## Per language (clean / unseen aug)

| language | unseen_archive | modern | unseen 3-way |
|---|---|---|---|
| ar | - | 1.00 / 0.89 | - |
| cs | - | 0.99 / 0.72 | - |
| da | 0.52 / 0.34 | 0.86 / 0.52 | - |
| de | 0.51 / 0.36 | 0.97 / 0.79 | - |
| el | - | 0.99 / 0.76 | - |
| en | 0.33 / 0.23 | 0.96 / 0.76 | - |
| es | - | 0.98 / 0.58 | - |
| et | - | - | - |
| fi | - | 0.87 / 0.68 | - |
| fr | 0.51 / 0.32 | 0.95 / 0.75 | - |
| he | 0.63 / 0.47 | 0.84 / 0.71 | - |
| hi | 0.76 / 0.61 | 0.87 / 0.72 | - |
| it | - | 0.89 / 0.53 | - |
| ja | - | 0.98 / 0.88 | - |
| ko | - | 1.00 / 0.80 | - |
| pl | - | 0.81 / 0.56 | - |
| pt | - | 0.98 / 0.96 | - |
| ru | - | 0.99 / 0.75 | - |
| sv | 0.72 / 0.44 | - | - |
| vi | 0.99 / 0.94 | 0.99 / 0.90 | - |
| zh | - | 1.00 / 0.93 | - |
| nl | - | - | 0.84 / 0.76 |
| th | - | - | 0.85 / 0.73 |
| uk | - | - | 0.94 / 0.70 |

## Most frequent wrong answer per seen language (clean)

- cs -> he
- da -> it
- de -> en
- el -> pl
- en -> fi
- es -> et
- et -> sv
- fi -> ja
- fr -> pt
- he -> pt
- hi -> ja
- it -> fi
- ja -> pl
- ko -> el
- pl -> de
- pt -> es
- ru -> he
- sv -> et
- vi -> en

## Per source (clean, closed-set)

| part/source/language | acc |
|---|---|
| known_source/aarhus_da/da | 0.910 |
| known_source/aida_fi/fi | 0.870 |
| known_source/bressay_pt/pt | 0.985 |
| known_source/casia_hwdb2_line/zh | 1.000 |
| known_source/cenatav_es/es | 0.980 |
| known_source/da_modern_pages/da | 0.863 |
| known_source/de_kurrent_xix_lines/de | 0.985 |
| known_source/de_lines/de | 0.970 |
| known_source/el_manuscript_lines/el | 1.000 |
| known_source/en_bentham/en | 0.960 |
| known_source/es_hist_pages/es | 0.985 |
| known_source/et_lines/et | 0.960 |
| known_source/fr_belfort/fr | 0.975 |
| known_source/haczech_cs/cs | 0.990 |
| known_source/he_biblia_lines/he | 1.000 |
| known_source/hwr200_ru/ru | 0.985 |
| known_source/iam_line/en | 0.960 |
| known_source/icdar13_el/el | 0.995 |
| known_source/iiit_hw_words_hi/hi | 0.990 |
| known_source/ja_office_memo/ja | 1.000 |
| known_source/khatt_lines/ar | 1.000 |
| known_source/khatt_paragraphs/ar | 1.000 |
| known_source/ko_strokes/ko | 1.000 |
| known_source/lam_it/it | 0.985 |
| known_source/matan_he_words/he | 0.990 |
| known_source/nexdata5711_ko/ko | 1.000 |
| known_source/pl_forensic/pl | 0.810 |
| known_source/pt_hist_pages/pt | 0.550 |
| known_source/rimes_line/fr | 0.955 |
| known_source/ru_school_notebooks/ru | 1.000 |
| known_source/starwiz_ko/ko | 0.995 |
| known_source/sv_riksarkivet_police_lines/sv | 1.000 |
| known_source/tb_it/it | 0.893 |
| known_source/tohoku_ja/ja | 0.980 |
| known_source/vi_hw_ocr/vi | 0.990 |
| known_source/viet_htr_vi/vi | 0.980 |
| unseen_archive/catmus_modern_hw/de | 0.510 |
| unseen_archive/catmus_modern_hw/en | 0.333 |
| unseen_archive/catmus_modern_hw/fr | 0.505 |
| unseen_archive/da_diem/da | 0.520 |
| unseen_archive/indic_hw_wild_hi/hi | 0.755 |
| unseen_archive/ivrit_ai_he/he | 0.633 |
| unseen_archive/sv_riksarkivet_svea_lines/sv | 0.725 |
| unseen_archive/vi_lines/vi | 0.990 |
