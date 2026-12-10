#!/bin/bash
#SBATCH -J solar-reps
#SBATCH -p RTX3090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH -o repeats_single_%j.out
#
# Three repeats of the single-node headline results, on one node:
#   A. step 2 communication: 1M panels, 2,500 panels/msg, tuned QoS, GPU and CPU (70 s each)
#   B. step 3 live loop with the trained models: 1M panels, GPU and CPU (480 s each)
# The original single runs are kept; repeat files get _rep1, _rep2, _rep3.
# Order is rep 1 (all settings), rep 2, rep 3, so a slow period on the shared
# cluster affects every setting rather than one.
# Expected time: about 11 min (A) + 58 min (B).

REPS=${REPS:-3}
echo "== repeats on node $(hostname)  $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1)  $(date)"

for i in $(seq 1 $REPS); do
  echo; echo "==================== repeat $i of $REPS : step 2 (communication) ===================="
  PANELS=1000000 MODES="gpu-pinned cpu" PPG=2500 QOS=solar_batch_qos_tuned.xml DUR=70 TAG_SUFFIX=_rep$i \
    bash ~/solar_project/step2/step2_run.sbatch
done

for i in $(seq 1 $REPS); do
  echo; echo "==================== repeat $i of $REPS : step 3 (live models) ===================="
  RUNS="1000000:gpu-pinned:1:1:11:480:1 1000000:cpu:1:1:11:480:1" TAG_SUFFIX=_rep$i \
    bash ~/solar_project/step3/step3b_live.sbatch
done
echo; echo "== done $(date)"
