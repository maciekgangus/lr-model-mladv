#!/usr/bin/env bash
# Train and score the three v6 data variants one after another on ONE GPU.
# Before each run, nvidia-smi must answer within 20 s and the GPU must be idle;
# otherwise the script stops instead of piling onto a busy or hung device.
#
#   GPU=0 nohup nice -n 19 bash scripts/run_v6.sh > logs/v6.log 2>&1 &
set -euo pipefail
GPU=${GPU:-0}
P=${P:-/bakha/vhome/mlesniak/lr-model/.venv/bin/python}
export PYTHONPATH=$PWD/src CUDA_VISIBLE_DEVICES=$GPU
for V in ${VARIANTS:-A B C}; do
  used=$(timeout 20 nvidia-smi -i "$GPU" --query-gpu=memory.used --format=csv,noheader,nounits) || {
    echo "nvidia-smi did not answer, stopping"; exit 1; }
  if [ "$used" -gt 1000 ]; then echo "GPU $GPU busy (${used} MiB), stopping"; exit 1; fi
  echo "=== v6$V start $(date)"
  $P -m lr_model.train.train_metric --config configs/v6${V}_line_cnn.yaml
  $P scripts/eval_frozen.py --run experiments/v6${V}_line_cnn --eval data/eval_v1
  echo "=== v6$V done $(date)"
done
