#!/usr/bin/env bash
# Augmentation ablation: the v3 model and data on one budget, with no train
# augmentation, the current one, and the current one plus content mixing
# (lr_model.augment.mix). Results under experiments/ablation_<arm>.
#
#   EPOCHS=10 STEPS=300 scripts/ablation.sh > logs/ablation.log 2>&1
set -u
cd "$(dirname "$0")/.."
BUDGET="--epochs ${EPOCHS:-10} --set train.steps_per_epoch=${STEPS:-300}"
RUN=ablation_none scripts/train_eval.sh configs/v3_line_cnn.yaml $BUDGET --set train.augment=false
RUN=ablation_current scripts/train_eval.sh configs/v3_line_cnn.yaml $BUDGET
RUN=ablation_mix scripts/train_eval.sh configs/v3_line_cnn.yaml $BUDGET --set train.mix_p=0.5
