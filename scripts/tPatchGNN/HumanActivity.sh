#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

python run.py \
  --is_training 1 \
  --model tPatchGNN \
  --model_id example_tpatchgnn_human_activity \
  --collate_mode patch \
  --data HumanActivity \
  --seq_len 3000 \
  --pred_len 1000 \
  --batch_size 32 \
  --eval_batch_size 32 \
  --train_epochs 50 \
  --patience 10 \
  --learning_rate 0.001 \
  --d_model 32 \
  --n_layers 1 \
  --n_heads 1 \
  --tf_layer 1 \
  --hop 1 \
  --node_dim 10 \
  --patch_len 300 \
  --te_dim 10 \
  --outlayer Linear \
  --loss mse \
  --seed "${SEED:-2024}" \
  --benchmark_eval \
  --checkpoints ./outputs/tPatchGNN/checkpoints \
  --results ./outputs/tPatchGNN/results \
  --logs ./outputs/tPatchGNN/logs \
  --gpu "${GPU:-0}"
