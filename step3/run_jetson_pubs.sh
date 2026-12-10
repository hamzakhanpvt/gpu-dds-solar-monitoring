#!/bin/bash
# Four DDS publisher processes (simulator v2, day 160 from 11:00, 1 s ticks).
# Used on the Jetson Orin Nano (subscriber on the same board: peer 127.0.0.1) and
# for edge-to-server runs (peer = the subscriber machine's IP address).
#
# Usage (Python env with rti.connext and numpy active):
#   export RTI_LICENSE_FILE=/path/to/rti_license.dat
#   bash run_jetson_pubs.sh <panels> <seconds> <subscriber-ip> [panels_per_message]
#   e.g. bash run_jetson_pubs.sh 1000000 300 127.0.0.1
set -u
N=${1:-100000}; DUR=${2:-300}; PEER=${3:?"give the subscriber's IP address"}; PPG=${4:-2500}
cd "$(dirname "$0")"
mkdir -p results
[ -f "${RTI_LICENSE_FILE:-}" ] || { echo "set RTI_LICENSE_FILE to the license file first"; exit 1; }
python3 -c "import rti.connextdds, numpy" 2>/dev/null || { echo "rti.connext or numpy not importable: activate the conda env first"; exit 1; }
export SOLAR_DOMAIN=49
# Discovery by address instead of multicast (Wi-Fi and Windows often block multicast).
export NDDS_DISCOVERY_PEERS="udpv4://$PEER,shmem://"
START=$(( $(date +%s) + 40 ))       # common first tick for all 4 processes (Jetson clock)
TAG=jetson_N${N}_ppg${PPG}
echo "== Jetson publishers: N=$N panels, $PPG panels/message, $DUR s, subscriber $PEER, first tick at $(date -d @$START +%T)"
for p in 0 1 2 3; do
  python3 -u solar_batch_pub.py --panels "$N" --ppg "$PPG" --qos solar_batch_qos_tuned.xml \
    --nprocs 4 --proc $p --sim v2 --sim-start-day 160 --sim-start-hour 11 \
    --period 1 --time-scale 1 --duration "$DUR" --start-at $START --wait-sub 35 \
    > results/${TAG}_pub$p.log 2>&1 &
done
wait
grep -h "DONE\|matched\|Error\|Traceback" results/${TAG}_pub*.log
echo "== logs: results/${TAG}_pub0..3.log  (sim median = Jetson CPU time to simulate its panels per tick)"
