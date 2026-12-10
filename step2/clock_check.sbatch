#!/bin/bash
#SBATCH -J clock-check
#SBATCH -p RTX3090
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:05:00
#SBATCH -o clock_check_%j.out
#
# Measures how far each node's clock is from a reference node's clock.
# Why: the multi-node latency is "subscriber clock at receive" minus "publisher
# clock at sample". If the two clocks differ, that difference is added to every
# latency. jrcai01 reports NTP not synchronised (ntp=no in job 48604).
#
# Usage (reference = the subscriber node of the runs, here jrcai06):
#   sbatch -N 3 --nodelist=jrcai01,jrcai06,jrcai09 clock_check.sbatch
#   REF=jrcai09 sbatch -N 2 --nodelist=jrcai06,jrcai09 clock_check.sbatch
# Output: "clock offset (server - this machine)" per node. A positive value means
# that node's clock is BEHIND the reference by that many ms.

PY=$HOME/.conda/envs/solar/bin/python
CO=$HOME/solar_project/step3/clock_offset.py
NODES=($(scontrol show hostnames "$SLURM_JOB_NODELIST"))
REF=${REF:-jrcai06}
PORT=$((19999 - (SLURM_JOB_ID % 300)))
on() { local h=$1; shift; srun -N1 -n1 -w $h --overlap bash -c "$*"; }

echo "== nodes: ${NODES[*]}   reference: $REF   port: $PORT"
for h in "${NODES[@]}"; do
  on $h 'echo "-- $(hostname): ntp_synchronized=$(timedatectl show -p NTPSynchronized --value 2>/dev/null) time=$(date +%H:%M:%S.%N)"'
done

on $REF "$PY $CO serve --port $PORT" &
SERVER=$!
sleep 3
for h in "${NODES[@]}"; do
  [ "$h" = "$REF" ] && continue
  IP=$(on $h "getent hosts $REF | awk '{print \$1; exit}'")
  echo; echo "== $h -> $REF ($IP)"
  on $h "$PY $CO measure $IP --port $PORT --n 300"
done
kill $SERVER 2>/dev/null
wait 2>/dev/null
echo; echo "done"
