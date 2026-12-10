#!/bin/bash
#SBATCH -J solar-multi
#SBATCH -p RTX3090
#SBATCH -N 3
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:40:00             # override with sbatch --time for long RUNS lists
#SBATCH -o multi_%j.out
#
# Multi-node experiment (tuned QoS, GPU pinned):
#   node A : 4 publisher processes (the "farm")
#   node B : subscriber 0           (always)
#   node C : subscriber 1           (only in runs with NSUBS=2)
# Data crosses the real network (UDP) instead of shared memory.
# Participants: 4 pub + up to 2 sub = 6 (license limit).
#
# v2: real IP for every node (v1 put 127.0.0.1 for node A), NIC speed/MTU,
#     and the kernel's UDP "receive buffer full" drop counter around every run.

export RTI_LICENSE_FILE=$HOME/rti_license.dat
export SOLAR_DOMAIN=48
PY=$HOME/.conda/envs/solar/bin/python
QOS=solar_batch_qos_tuned.xml
MODE=gpu-pinned
DUR=${DUR:-70}
cd ~/solar_project/step2
mkdir -p results_multi

NODES=($(scontrol show hostnames "$SLURM_JOB_NODELIST"))
A=${NODES[0]}; B=${NODES[1]}; C=${NODES[2]:-$B}     # 2-node jobs: no node C (1 subscriber only)
on() { local h=$1; shift; srun -N1 -n1 -w $h --overlap bash -c "$*"; }
# resolve each node's address FROM ANOTHER node (a node resolves itself to 127.x)
IP_A=$(on $B "getent hosts $A | awk '{print \$1; exit}'")
IP_B=$(on $A "getent hosts $B | awk '{print \$1; exit}'")
IP_C=$(on $A "getent hosts $C | awk '{print \$1; exit}'")
export NDDS_DISCOVERY_PEERS="shmem://,udpv4://$IP_A,udpv4://$IP_B,udpv4://$IP_C"
# stop early if Slurm could not launch on a node (e.g. "can't find address for host ... check slurm.conf")
if [ -z "$IP_A" ] || [ -z "$IP_B" ] || [ -z "$IP_C" ]; then
  echo "ABORT: could not reach every node with srun (IP_A='$IP_A' IP_B='$IP_B' IP_C='$IP_C')."
  echo "       Resubmit with that node excluded, e.g. --exclude=jrcai07,jrcai10"
  exit 1
fi

echo "== publishers on $A ($IP_A) | sub 0 on $B ($IP_B) | sub 1 on $C ($IP_C)"
echo "== discovery peers: $NDDS_DISCOVERY_PEERS"
for h in $A $B $C; do
  on $h 'IF=$(ip route get '"$IP_C"' 2>/dev/null | grep -o "dev [^ ]*" | cut -d" " -f2); [ -z "$IF" ] && IF=lo;
         echo "-- $(hostname): iface=$IF speed=$(cat /sys/class/net/$IF/speed 2>/dev/null)Mb/s mtu=$(cat /sys/class/net/$IF/mtu) rmem_max=$(cat /proc/sys/net/core/rmem_max) wmem_max=$(cat /proc/sys/net/core/wmem_max) ntp=$(timedatectl show -p NTPSynchronized --value 2>/dev/null)"'
done
echo "-- ping A->B: $(on $A "ping -c 5 -q $IP_B | tail -1")"
echo "-- ping A->C: $(on $A "ping -c 5 -q $IP_C | tail -1")"

# Kernel counters on a node: UDP datagrams dropped because the socket receive
# buffer was full, and IP packets that could not be reassembled from fragments
# (a 35 KB message is ~24 fragments; one lost fragment loses the message)
snmp() { on $1 "awk -v want=$2 '\$1==want\":\"{n++; if(n==1){for(i=2;i<=NF;i++) h[i]=\$i} else for(i=2;i<=NF;i++) v[h[i]]=\$i} END{print v[\"$3\"]}' /proc/net/snmp"; }
rcvbuf_err() { snmp $1 Udp RcvbufErrors; }
reasm_err()  { snmp $1 Ip ReasmFails; }

# Runs: "panels:panels_per_message:n_subscribers:spread_ms[:qos[:f16]]"
#   qos  tuned (default) | flow  (solar_batch_qos_flow.xml: RTI FlowController paces the writes)
#   f16  0 (default)     | 1     (16-bit half-float V, I, P: 7 instead of 13 bytes per panel)
RUNS=${RUNS:-"1000000:2500:1:0 1000000:2500:1:150 1000000:2500:1:400 2000000:2500:2:200 1000000:2500:1:0 1000000:2500:1:150 1000000:2500:1:400 2000000:2500:2:200"}

RI=0
for R in $RUNS; do
  RI=$((RI + 1))
  IFS=: read N PPG NS SPREAD QK F16 <<< "$R"; SPREAD=${SPREAD:-0}; QK=${QK:-tuned}; F16=${F16:-0}
  if [ "$QK" = flow ]; then QOS=solar_batch_qos_flow.xml; QS=_flow; else QOS=solar_batch_qos_tuned.xml; QS=; fi
  if [ "$F16" = 1 ]; then F16ARG=--f16; FS=_f16; else F16ARG=; FS=; fi
  TAG=${TAG_PREFIX}r${RI}_N${N}_ppg${PPG}_subs${NS}_spread${SPREAD}${QS}${FS}   # TAG_PREFIX optional, e.g. rep_
  echo; echo "################ $TAG ################"
  E0B=$(rcvbuf_err $B); E0C=$(rcvbuf_err $C); F0B=$(reasm_err $B); F0C=$(reasm_err $C)
  SUBS=""
  for s in $(seq 0 $((NS - 1))); do
    H=$([ $s -eq 0 ] && echo $B || echo $C)
    srun -N1 -n1 -w $H --overlap --gres=gpu:1 \
      $PY solar_batch_sub.py --panels $N --ppg $PPG --qos $QOS --mode $MODE $F16ARG \
          --nsubs $NS --sub-index $s --duration $((DUR + 40)) \
          --out results_multi/${TAG}_sub$s > results_multi/${TAG}_sub$s.log 2>&1 &
    SUBS="$SUBS $!"
  done
  sleep 8
  START=$(( $(date +%s) + 15 ))
  on $A "for p in 0 1 2 3; do
      $PY solar_batch_pub.py --panels $N --ppg $PPG --qos $QOS --nprocs 4 --proc \$p $F16ARG \
          --nsubs $NS --spread-ms $SPREAD --duration $DUR --start-at $START --wait-sub 20 \
          > results_multi/${TAG}_pub\$p.log 2>&1 &
    done; wait" &
  PUBSTEP=$!
  wait $SUBS
  wait $PUBSTEP 2>/dev/null
  E1B=$(rcvbuf_err $B); E1C=$(rcvbuf_err $C); F1B=$(reasm_err $B); F1C=$(reasm_err $C)
  for s in $(seq 0 $((NS - 1))); do
    echo "---- subscriber $s ----"
    sed -n '/SUMMARY/,$p' results_multi/${TAG}_sub$s.log | grep -v "RTI LICENSE\|license limits\|Discovering a maximum\|evaluations@rti.com\|^$"
  done
  echo "kernel UDP receive-buffer drops during run: $B $((E1B - E0B))   $C $((E1C - E0C))"
  echo "kernel IP reassembly failures during run:   $B $((F1B - F0B))   $C $((F1C - F0C))"
  grep -h DONE results_multi/${TAG}_pub*.log
  sleep 5
done
