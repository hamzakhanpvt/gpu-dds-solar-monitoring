#!/bin/bash
# Step 2c: communication follow-ups (3 repeats each, interleaved).
#
# Job 1, 2 nodes (any two except jrcai07; node names and link speed are logged), 1M panels:
#   a  no pacing                       (burst; the case that lost samples before)
#   b  app pacing 150 ms               (the 210 ms result, as a same-day reference)
#   c  RTI FlowController, no app pacing
#   d  16-bit payload + app pacing 150 ms
#   e  16-bit payload, no pacing
# Job 2, 3 nodes (publishers, subscriber 0, subscriber 1), 2M panels split over
#   2 subscribers: app pacing 150 ms, with 32-bit and with 16-bit payload.
# Job 2 starts after job 1 (no two DDS experiments on domain 48 at once).
#
# Usage: bash submit_comm_followups.sh
#        AFTER=47874 bash submit_comm_followups.sh   # wait for another job on the same nodes first
set -e
cd ~/solar_project/step2
R1=""
for i in 1 2 3; do
  R1="$R1 1000000:2500:1:0:tuned:0 1000000:2500:1:150:tuned:0 1000000:2500:1:0:flow:0 1000000:2500:1:150:tuned:1 1000000:2500:1:0:tuned:1"
done
DEP=${AFTER:+--dependency=afterany:$AFTER}
J1=$(RUNS="$R1" TAG_PREFIX=c2c_ sbatch --parsable $DEP -N 2 --exclude=jrcai07 --time=01:30:00 \
     -o comm_followups_%j.out step2_multinode.sbatch)
echo "job 1 (1M, 2 nodes, 15 runs): $J1"

R2=""
for i in 1 2 3; do
  R2="$R2 2000000:2500:2:150:tuned:0 2000000:2500:2:150:tuned:1"
done
J2=$(RUNS="$R2" TAG_PREFIX=c2c_ sbatch --parsable -N 3 --exclude=jrcai07 --time=00:50:00 \
     --dependency=afterany:$J1 -o comm_followups_2M_%j.out step2_multinode.sbatch)
echo "job 2 (2M, 3 nodes, 6 runs, after $J1): $J2"
echo "check: squeue -u \$USER ; grep -E '#####|end-to-end|within 1 s|samples lost|kernel' comm_followups_${J1}.out"
