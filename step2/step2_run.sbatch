#!/bin/bash
#SBATCH -J solar-step2
#SBATCH -p RTX3090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH -o step2_%j.out
#
# Runs 1 subscriber + 4 publishers on ONE node (5 participants, license max 6)
# for every panel count and processing mode, 70 s each.
# Optional env: TAG_SUFFIX (added to result names, e.g. _rep1).

export RTI_LICENSE_FILE=$HOME/rti_license.dat
export SOLAR_DOMAIN=47                  # unusual domain id: avoids other users' DDS traffic
PY=$HOME/.conda/envs/solar/bin/python
cd ~/solar_project/step2
mkdir -p results

PANELS=${PANELS:-"1000 10000 100000"}
MODES=${MODES:-"cpu gpu-pageable gpu-pinned"}
QOS=${QOS:-solar_batch_qos.xml}   # QoS file (solar_batch_qos_tuned.xml = tuned)
PPG=${PPG:-250}                 # panels per DDS message (max 2500)
NPUB=4
DUR=${DUR:-70}

echo "== PPG=$PPG QOS=$QOS  node $(hostname)  $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1)"
for N in $PANELS; do
  for MODE in $MODES; do
    TAG=N${N}_${MODE}; [ "$PPG" != 250 ] && TAG=${TAG}_ppg${PPG}; [ "$QOS" != solar_batch_qos.xml ] && TAG=${TAG}_tuned
    TAG=${TAG}${TAG_SUFFIX}              # e.g. _rep2 for repeated runs (optional)
    echo; echo "################ $TAG ################"
    $PY solar_batch_sub.py --panels $N --ppg $PPG --qos $QOS --mode $MODE --duration $((DUR + 30)) \
        --out results/$TAG > results/${TAG}_sub.log 2>&1 &
    SUB=$!
    sleep 4
    START=$(( $(date +%s) + 12 ))         # common tick-0 time for all publishers
    PUBS=""
    for p in $(seq 0 $((NPUB - 1))); do
      $PY solar_batch_pub.py --panels $N --ppg $PPG --qos $QOS --nprocs $NPUB --proc $p --duration $DUR --start-at $START \
          > results/${TAG}_pub$p.log 2>&1 &
      PUBS="$PUBS $!"
    done
    wait $SUB
    kill $PUBS 2>/dev/null; wait $PUBS 2>/dev/null
    sed -n '/SUMMARY/,$p' results/${TAG}_sub.log
    grep DONE results/${TAG}_pub*.log
    sleep 3                               # let participants leave before the next run
  done
done
