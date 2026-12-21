#!/usr/bin/env bash
# Train a metric model, then evaluate both its best-by-val and its last checkpoint
# on test, holdout and the held-out languages. Val shares sources with train, so
# best-by-val can favour a model that matches sources; the last one is scored too.
#
#   GPU=0 scripts/train_eval.sh configs/v3_line_cnn.yaml > logs/train_eval_v3.log 2>&1
#
# Arguments after the config go to train_metric (e.g. --set train.mix_p=0.5); RUN
# overrides the run name. PYTHON overrides the interpreter (default: the repo's .venv).
set -u
cd "$(dirname "$0")/.."
mkdir -p logs
export PYTHONPATH=$PWD/src CUDA_VISIBLE_DEVICES=${GPU:-0}
P=${PYTHON:-.venv/bin/python}
CFG=$1
shift
RUN=${RUN:-$($P -c "import yaml, sys; print(yaml.safe_load(open(sys.argv[1]))['run_name'])" "$CFG")}
log() { echo "[$(date +%T)] $*"; }

log "train $RUN"
$P -m lr_model.train.train_metric --config "$CFG" --run-name "$RUN" "$@" > "logs/train_$RUN.log" 2>&1 || { log "training failed"; exit 1; }
cp -r "experiments/$RUN" "experiments/${RUN}_last"
cp "experiments/$RUN/checkpoints/last.pt" "experiments/${RUN}_last/checkpoints/best.pt"
for R in "$RUN" "${RUN}_last"; do
  log "evaluate $R"
  for s in test holdout; do $P -m lr_model.eval.evaluate --run "experiments/$R" --split $s; done
  $P -m lr_model.eval.unseen --run "experiments/$R"
done
log "done: $RUN"
