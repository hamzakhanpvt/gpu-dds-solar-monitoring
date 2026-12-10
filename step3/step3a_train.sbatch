#!/bin/bash
#SBATCH -J solar-train
#SBATCH -p RTX3090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH -o step3a_%j.out
#
# Step 3a: generate simulated history (CPU), train forecaster + anomaly model
# on the GPU, evaluate on the held-out last days. No DDS, so this job can run
# at the same time as DDS experiments.

PY=$HOME/.conda/envs/solar/bin/python
cd ~/solar_project/step3
echo "== node $(hostname)  $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1)"

DAYS=${DAYS:-180}; GROUPS_=${GROUPS_:-40}; EPISODES=${EPISODES:-1500}
echo "== generating history: $DAYS days, $GROUPS_ groups, $EPISODES anomaly episodes"
/usr/bin/time -f "   (history generation: %e s, peak %M KB)" \
  $PY gen_history.py --days $DAYS --groups $GROUPS_ --episodes $EPISODES --out data

echo; echo "== training on GPU"
$PY train.py --data data --models models

echo; echo "== same training on CPU (for the training-time comparison)"
$PY train.py --data data --models models_cpu --cpu | sed -n '/training time/,$p'
