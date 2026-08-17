#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

python run.py \
  --is_training 1 \
  --model SeFT \
  --model_id example_seft_human_activity \
  --data HumanActivity \
  --seq_len 3000 \
  --pred_len 1000 \
  --batch_size 32 \
  --eval_batch_size 32 \
  --train_epochs 50 \
  --patience 10 \
  --learning_rate 0.001 \
  --d_model 128 \
  --n_layers 3 \
  --e_layers 2 \
  --n_heads 4 \
  --te_dim 4 \
  --dropout 0.1 \
  --features M \
  --loss mse \
  --seed "${SEED:-2024}" \
  --benchmark_eval \
  --checkpoints ./outputs/SeFT/checkpoints \
  --results ./outputs/SeFT/results \
  --logs ./outputs/SeFT/logs \
  --gpu "${GPU:-0}"
