#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

python run.py \
  --is_training 1 \
  --model KAFNet \
  --model_id example_kaf_human_activity \
  --data HumanActivity \
  --seq_len 3000 \
  --pred_len 1000 \
  --batch_size 32 \
  --eval_batch_size 32 \
  --train_epochs 50 \
  --patience 10 \
  --learning_rate 0.001 \
  --d_model 16 \
  --preconvdim 32 \
  --n_layers 1 \
  --n_heads 1 \
  --gaussion_kernels 4 \
  --te_dim 10 \
  --loss mse \
  --seed "${SEED:-2024}" \
  --benchmark_eval \
  --checkpoints ./outputs/KAFNet/checkpoints \
  --results ./outputs/KAFNet/results \
  --logs ./outputs/KAFNet/logs \
  --gpu "${GPU:-0}"
