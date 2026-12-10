#!/bin/bash
# Chain the whole of step 3 on the cluster:
#   1. regenerate training data (CPU only, not blocked by the group GPU limit)
#   2. train on the GPU (and time the same training on the CPU)
#   3. live runs with the trained models
# Usage: bash submit_step3.sh          (GPU training)
#        bash submit_step3.sh cpu      (train on CPU: use when GPUs are busy)
set -e
cd ~/solar_project/step3
PY='$HOME/.conda/envs/solar/bin/python'

GEN=$(sbatch --parsable -p RTX3090 --cpus-per-task=4 --mem=16G --time=00:45:00 -J solar-gen \
      -o step3a_gen_%j.out \
      --wrap "cd ~/solar_project/step3 && rm -rf data && $PY gen_history.py --out data")
echo "data generation : job $GEN"

if [ "$1" = "cpu" ]; then
  TRAIN=$(sbatch --parsable -p RTX3090 --cpus-per-task=8 --mem=24G --time=00:45:00 -J solar-train-cpu \
          -o step3a_train_%j.out --dependency=afterok:$GEN \
          --wrap "cd ~/solar_project/step3 && $PY train.py --data data --models models --cpu")
else
  TRAIN=$(sbatch --parsable -p RTX3090 --gres=gpu:1 --cpus-per-task=8 --mem=24G --time=00:45:00 -J solar-train \
          -o step3a_train_%j.out --dependency=afterok:$GEN \
          --wrap "cd ~/solar_project/step3 && $PY train.py --data data --models models && $PY train.py --data data --models models_cpu --cpu | sed -n '/training time/,\$p'")
fi
echo "training        : job $TRAIN"

LIVE=$(sbatch --parsable --dependency=afterok:$TRAIN step3b_live.sbatch)
echo "live runs       : job $LIVE"
echo "watch with: squeue -u \$USER"
