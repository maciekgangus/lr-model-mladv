#!/usr/bin/env bash
# Augmentation report: the same real train lines through the old (origin/main,
# v3) and the new (this checkout, v4) training dataset, single-operation sheets
# for several scripts, and the executed notebook notebooks/augmentation.ipynb.
#
#   scripts/augment_report.sh > logs/augment_report.log 2>&1
#
# PYTHON overrides the interpreter (default: the repo's .venv); a PYTHONPATH set by the
# caller (e.g. extra notebook packages) is kept after the code's src.
set -eu
cd "$(dirname "$0")/.."
EXTRA=${PYTHONPATH:-}
export PYTHONPATH=$PWD/src${EXTRA:+:$EXTRA}
P=${PYTHON:-.venv/bin/python}
OUT=docs/img/augment
MAIN=${MAIN:-/tmp/lr-model-main-$USER}
log() { echo "[$(date +%T)] $*"; }

git fetch -q origin main
[ -d "$MAIN" ] || git worktree add -q --detach "$MAIN" origin/main
git -C "$MAIN" checkout -q --detach origin/main
for d in data experiments; do [ -e "$MAIN/$d" ] || ln -s "$PWD/$d" "$MAIN/$d"; done

log "before: origin/main, v3"
PYTHONPATH=$MAIN/src${EXTRA:+:$EXTRA} $P scripts/aug_samples.py --config "$MAIN/configs/v3_line_cnn.yaml" --out $OUT/before
log "after: this checkout, v4"
$P scripts/aug_samples.py --config configs/v4_line_cnn.yaml --out $OUT/after
for lang in en da ru el ar he hi zh ja ko; do
  log "operations: $lang"
  $P scripts/aug_gallery.py --lang "$lang" --bg-dir data/processed/backgrounds --out "$OUT/ops_$lang.png"
done
log "notebook"
(cd notebooks && $P -m jupyter nbconvert --to notebook --execute --inplace augmentation.ipynb)
log "done"
