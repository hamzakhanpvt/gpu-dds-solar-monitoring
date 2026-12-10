#!/bin/bash
# Submit all repeat experiments (3 runs each) in a safe order.
#
#   job 1  single-node repeats (step 2 + step 3 live)   on $NODE        ~1 h 10 min
#   job 2  Triton live repeats (gRPC + HTTP)            on $NODE        ~1 h 05 min   after job 1
#   job 3  multi-node repeat, 1M, 150 ms pacing         jrcai06 -> 09   ~8 min        after job 2
#   job 4  training with seeds 0, 1, 2 (no DDS)         other nodes                   runs alongside
#
# Jobs 1-3 use DDS, so they run one after another (no shared domain, no
# competition for CPU/GPU/network between our own runs). Training uses no DDS and
# is kept off the measurement nodes so it can't slow down the latency runs.
#
# Usage: bash submit_repeats.sh            (measurement node jrcai09)
#        NODE=jrcai06 bash submit_repeats.sh
set -e
NODE=${NODE:-jrcai09}
cd ~/solar_project/step3
[ -f data/forecast.npz ] && [ -f data/anomaly.npz ] || { echo "step3/data missing: training data not found"; exit 1; }
PY='$HOME/.conda/envs/solar/bin/python'

J1=$(sbatch --parsable --nodelist=$NODE repeats_single.sbatch)
echo "1. single-node repeats  : job $J1  (node $NODE)"

J2=$(REPS=3 BENCH=0 sbatch --parsable --nodelist=$NODE --dependency=afterany:$J1 \
     -o repeats_triton_%j.out step3c_triton.sbatch)
echo "2. Triton repeats       : job $J2  (after $J1)"

J3=$(cd ~/solar_project/step2 && RUNS="1000000:2500:1:150 1000000:2500:1:150 1000000:2500:1:150" TAG_PREFIX=rep_ \
     sbatch --parsable -N 2 --nodelist=jrcai06,jrcai09 --dependency=afterany:$J2 \
     -o repeats_multi_%j.out step2_multinode.sbatch)
echo "3. multi-node repeats   : job $J3  (after $J2; publishers jrcai06 -> subscriber jrcai09)"

J4=$(sbatch --parsable -p RTX3090 --gres=gpu:1 --cpus-per-task=8 --mem=24G --time=01:30:00 -J solar-seeds \
     --exclude=jrcai01,jrcai06,jrcai09,jrcai10 -o repeats_train_%j.out \
     --wrap "cd ~/solar_project/step3 && for s in 0 1 2; do $PY train.py --data data --models models_seed\$s --seed \$s; done")
echo "4. training seeds 0,1,2 : job $J4  (models_seed0..2; models/ is not touched)"

echo "watch with: squeue -u \$USER"
echo "when all four are done: $HOME/.conda/envs/solar/bin/python ~/solar_project/step3/repeats_summary.py"
