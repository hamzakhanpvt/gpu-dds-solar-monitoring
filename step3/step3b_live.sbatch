#!/bin/bash
#SBATCH -J solar-live
#SBATCH -p RTX3090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH -o step3b_%j.out
#
# Optional env: SUB_EXTRA (extra subscriber options, e.g. Triton), TAG_SUFFIX.
# The subscriber is stopped after DUR+400 s at the latest (safety net against a hung exit).
# Step 3b: trained models inside the live loop (4 publishers + 1 subscriber on
# one node, tuned QoS, 2,500 panels per message, simulator v2, test day 160).
#
# RUNS entries "panels:mode:period_s:time_scale:start_hour:duration_s:score"
#   live runs  : 1 s ticks (period 1, time scale 1) -> latency + anomaly scores
#   fast run   : 10 sim-s per tick (period 0.1, time scale 100) over 25 sim hours
#                -> per-minute rollups, forecasts scored live, daily energy

export RTI_LICENSE_FILE=$HOME/rti_license.dat
export SOLAR_DOMAIN=49
PY=$HOME/.conda/envs/solar/bin/python
QOS=solar_batch_qos_tuned.xml
MODELS=${MODELS:-models}
PPG=2500
cd ~/solar_project/step3
mkdir -p results
echo "== node $(hostname)  $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1)  models=$MODELS"

# Live runs last 480 s; anomaly scoring starts at tick 180 (alarm persistence filled).
RUNS=${RUNS:-"100000:gpu-pinned:1:1:11:480:1 100000:cpu:1:1:11:480:1 1000000:gpu-pinned:1:1:11:480:1 1000000:cpu:1:1:11:480:1 100000:gpu-pinned:0.1:100:0:900:0"}

for R in $RUNS; do
  IFS=: read N MODE PERIOD TSCALE HOUR DUR SCORE <<< "$R"
  TAG=N${N}_${MODE}_p${PERIOD}_x${TSCALE}${TAG_SUFFIX}
  echo; echo "################ $TAG  (start ${HOUR}:00 day 160, ${DUR} s) ################"
  EXTRA=""; [ "$SCORE" = 0 ] && EXTRA="--no-anomaly-score"
  timeout $((DUR + 400)) $PY solar_live_sub.py --panels $N --ppg $PPG --qos $QOS --mode $MODE --models $MODELS \
      --period $PERIOD --duration $((DUR + 60)) --out results/$TAG $EXTRA $SUB_EXTRA > results/${TAG}_sub.log 2>&1 &
  SUB=$!
  sleep 10
  START=$(( $(date +%s) + 12 ))
  PUBS=""
  for p in 0 1 2 3; do
    $PY solar_batch_pub.py --panels $N --ppg $PPG --qos $QOS --nprocs 4 --proc $p --sim v2 \
        --sim-start-day 160 --sim-start-hour $HOUR --period $PERIOD --time-scale $TSCALE \
        --duration $DUR --start-at $START --wait-sub 30 > results/${TAG}_pub$p.log 2>&1 &
    PUBS="$PUBS $!"
  done
  wait $SUB
  kill $PUBS 2>/dev/null; wait $PUBS 2>/dev/null
  sed -n '/SUMMARY/,$p' results/${TAG}_sub.log | grep -v "RTI LICENSE\|license limits\|Discovering a maximum\|evaluations@rti.com\|^$"
  grep -h DONE results/${TAG}_pub*.log
  sleep 5
done
