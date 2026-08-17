#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

python run.py \
  --is_training 1 \
  --model mTAN \
  --model_id example_mtan_human_activity \
  --data HumanActivity \
  --seq_len 3000 \
  --pred_len 1000 \
  --batch_size 32 \
  --eval_batch_size 32 \
  --train_epochs 50 \
  --patience 10 \
  --learning_rate 0.001 \
  --weight_decay 0.0001 \
  --d_model 128 \
  --latents 32 \
  --n_heads 1 \
  --k_iwae 10 \
  --mtan_num_ref_points 128 \
  --mtan_std 0.01 \
  --loss mse \
  --seed "${SEED:-2024}" \
  --benchmark_eval \
  --checkpoints ./outputs/mTAN/checkpoints \
  --results ./outputs/mTAN/results \
  --logs ./outputs/mTAN/logs \
  --gpu "${GPU:-0}"
