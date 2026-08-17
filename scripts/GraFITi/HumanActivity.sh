#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

python run.py \
  --is_training 1 \
  --model GraFITi \
  --model_id example_GraFITi_human_activity \
  --data HumanActivity \
  --seq_len 3000 \
  --pred_len 1000 \
  --batch_size 32 \
  --eval_batch_size 32 \
  --train_epochs 50 \
  --patience 10 \
  --learning_rate 0.001 \
  --d_model 128 \
  --n_layers 4 \
  --n_heads 1 \
  --loss mse \
  --seed "${SEED:-2024}" \
  --benchmark_eval \
  --checkpoints ./outputs/GraFITi/checkpoints \
  --results ./outputs/GraFITi/results \
  --logs ./outputs/GraFITi/logs \
  --gpu "${GPU:-0}"
