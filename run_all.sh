#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

GPUS="${GPUS:-0}"
MODELS="APN,ASTGI,GRU_D,GraFITi,HyperIMTS,KAFNet,SeFT,mTAN,tPatchGNN"
DATASETS="CESNET,FNSPID,GDELT,HumanActivity,RepoHealth,StudentLife,USHCN_DeBrouwer2019"
SEEDS="${SEEDS:-2024}"

python run_benchmark.py \
  --gpus "$GPUS" \
  --models "$MODELS" \
  --datasets "$DATASETS" \
  --seeds "$SEEDS" \
  --resume \
  "$@"
