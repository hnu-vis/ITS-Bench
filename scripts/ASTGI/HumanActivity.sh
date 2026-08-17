#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

python run.py \
  --is_training 1 \
  --model ASTGI \
  --model_id example_astgi_human_activity \
  --data HumanActivity \
  --seq_len 3000 \
  --pred_len 1000 \
  --batch_size 8 \
  --eval_batch_size 8 \
  --train_epochs 50 \
  --patience 10 \
  --learning_rate 0.001 \
  --d_model 128 \
  --k_neighbors 96 \
  --channel_dim 64 \
  --te_dim 128 \
  --mlp_ratio 4.0 \
  --channel_dist_weight 1.0 \
  --n_layers 2 \
  --dropout 0.1 \
  --features M \
  --loss mse \
  --seed "${SEED:-2024}" \
  --benchmark_eval \
  --checkpoints ./outputs/ASTGI/checkpoints \
  --results ./outputs/ASTGI/results \
  --logs ./outputs/ASTGI/logs \
  --gpu "${GPU:-0}"
