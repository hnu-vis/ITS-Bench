#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

python run.py \
  --is_training 1 \
  --model APN \
  --model_id example_apn_USHCN \
  --data USHCN_DeBrouwer2019 \
  --seq_len 150 \
  --pred_len 50 \
  --batch_size 32 \
  --eval_batch_size 32 \
  --train_epochs 50 \
  --patience 10 \
  --learning_rate 0.01 \
  --d_model 6 \
  --n_layers 2 \
  --n_pathches 100 \
  --n_heads 8 \
  --te_dim 32 \
  --dropout 0.1 \
  --features M \
  --loss mse \
  --seed "${SEED:-2024}" \
  --benchmark_eval \
  --checkpoints ./outputs/APN/checkpoints \
  --results ./outputs/APN/results \
  --logs ./outputs/APN/logs \
  --gpu "${GPU:-0}"
