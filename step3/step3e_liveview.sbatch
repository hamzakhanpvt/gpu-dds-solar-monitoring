#!/bin/bash
#SBATCH -J solar-view
#SBATCH -p RTX3090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --exclude=jrcai01,jrcai10
#SBATCH -o step3e_%j.out
#
# Step 3e: panel -> screen within 1 s. The live system (4 publishers + subscriber
# with the trained models, GPU, tuned QoS) with the subscriber's web view on.
# Open the page in your browser through an SSH tunnel (command printed below);
# the page acknowledges every tick once painted and the subscriber records
# sample -> on-screen latency (upper bound, includes the ack's trip back).
# Two runs, 5 min each: 100k panels, then 1M panels. Keep the page open: it
# reconnects to the second run by itself.

cd ~/solar_project/step3
PORT=$((19000 + SLURM_JOB_ID % 500))
NODE=$(hostname)
echo "== live view: node $NODE port $PORT"
echo "== on your PC:   ssh -L 8765:$NODE:$PORT <user>@<cluster-login-node>"
echo "== then open:    http://localhost:8765/"
echo "== first ticks about 40 s after this line; run 1 = 100k panels, run 2 = 1M panels"
echo
RUNS="100000:gpu-pinned:1:1:11:300:1 1000000:gpu-pinned:1:1:11:300:1" \
SUB_EXTRA="--live-port $PORT" TAG_SUFFIX=_liveview bash step3b_live.sbatch
