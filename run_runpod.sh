#!/usr/bin/env bash
# Full experiment on one GPU (RunPod PyTorch template). Usage:  bash run_runpod.sh
# Runs 2 variants x 3 seeds = 6 trainings IN PARALLEL on the same GPU (the model has only
# ~300k parameters, so one run cannot saturate a modern GPU), then the baselines and the table.
set -euo pipefail
cd "$(dirname "$0")"
pip install -q -r requirements.txt
mkdir -p logs results
nvidia-smi --query-gpu=name,memory.total --format=csv
for v in paper tuned; do
  for s in 1 2 3; do
    nohup python train.py --variant $v --seed $s > logs/${v}_seed${s}.log 2>&1 &
  done
done
python baselines.py > logs/baselines.log 2>&1
echo "6 runs started. Watch with:  tail -f logs/paper_seed1.log"
wait
python aggregate.py | tee results/results_table.md
