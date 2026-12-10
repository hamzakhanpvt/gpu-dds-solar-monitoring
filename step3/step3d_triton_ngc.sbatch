#!/bin/bash
#SBATCH -J solar-ngc
#SBATCH -p RTX3090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --time=01:45:00
#SBATCH --exclude=jrcai01,jrcai10
#SBATCH -o step3d_%j.out
#
# Step 3d: the anomaly model served by NVIDIA's OFFICIAL Triton Inference Server
# container from NGC (nvcr.io/nvidia/tritonserver:24.08-py3, the runtime NIM is
# built on), with the model as ONNX on the ONNX Runtime GPU backend.
# Same tests as step 3c (PyTriton), so the two serving paths compare directly:
#   0. export models/anomaly.npz -> triton_repo/solar_anomaly/1/model.onnx (if missing)
#   1. start the container on this node's GPU, wait until the model is ready
#   2. benchmark: in-process GPU vs CPU vs Triton gRPC vs Triton HTTP (10k/100k/1M)
#   3. live runs (1 s ticks, 480 s, 1M panels) through the server, REPS x (gRPC, HTTP)
# Env: REPS (default 3), BENCH=0 to skip step 2, SIF to use another image,
#      SHM=1: CUDA shared memory (benchmark adds the -cudashm rows; live runs use it).

PY=$HOME/.conda/envs/solar/bin/python
ONNXPY=${ONNXPY:-$HOME/.venvs/onnx/bin/python}     # separate small env with numpy + onnx (keeps protobuf out of solar)
SIF=${SIF:-containers/tritonserver_24.08.sif}
cd ~/solar_project/step3
mkdir -p results
B=$((18000 + (SLURM_JOB_ID % 300) * 3))          # job-specific ports (shared nodes)
HTTP=$B; GRPC=$((B + 1)); MET=$((B + 2))
echo "== node $(hostname)  $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1)  GPU $CUDA_VISIBLE_DEVICES  ports http $HTTP grpc $GRPC"
echo "== image $SIF ($(du -h $SIF | cut -f1))"

echo "== 0. ONNX model"
if [ ! -f triton_repo/solar_anomaly/1/model.onnx ]; then
  $ONNXPY export_onnx.py --models models --data data --repo triton_repo || { echo "export failed"; exit 1; }
else
  echo "   triton_repo/solar_anomaly/1/model.onnx exists"
fi
cat triton_repo/solar_anomaly/config.pbtxt

echo "== 1. starting the NGC Triton container"
# --nv: the node's NVIDIA driver inside the container; --cleanenv: none of our conda
# variables leak in, but keep Slurm's GPU assignment.
apptainer exec --nv --cleanenv --env CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES \
  --bind $PWD/triton_repo:/models $SIF \
  tritonserver --model-repository=/models --http-port=$HTTP --grpc-port=$GRPC --metrics-port=$MET \
  > results/triton_ngc_server_${SLURM_JOB_ID}.log 2>&1 &
SRV=$!
t0=$(date +%s)
for i in $(seq 1 150); do
  $PY -c "from triton_infer import TritonInfer; import sys; sys.exit(0 if TritonInfer('localhost:$GRPC','grpc').ready() else 1)" 2>/dev/null && break
  kill -0 $SRV 2>/dev/null || break
  sleep 2
done
if ! $PY -c "from triton_infer import TritonInfer; import sys; sys.exit(0 if TritonInfer('localhost:$GRPC','grpc').ready() else 1)"; then
  echo "   server did not become ready; last lines of its log:"; tail -40 results/triton_ngc_server_${SLURM_JOB_ID}.log
  kill $SRV 2>/dev/null; exit 1
fi
echo "   ready after $(( $(date +%s) - t0 )) s"
grep -E "Triton Server|onnxruntime|solar_anomaly|READY|Started" results/triton_ngc_server_${SLURM_JOB_ID}.log | head -15

if [ "${BENCH:-1}" = 1 ]; then
  echo; echo "== 2. benchmark (official NGC Triton, ONNX Runtime GPU backend)"
  timeout 1200 $PY triton_bench.py --grpc localhost:$GRPC --http localhost:$HTTP $([ "${SHM:-0}" = 1 ] && echo --cudashm) \
    || { echo "benchmark failed: stopping before the live runs"; kill $SRV; exit 1; }
fi

echo; echo "== 3. live runs, inference through the NGC Triton server"
REPS=${REPS:-3}
for i in $(seq 1 $REPS); do
  SFX=""; [ "$REPS" -gt 1 ] && SFX="_rep$i"
  if [ "${SHM:-0}" = 1 ]; then K=-shm; T=-cudashm; else K=; T=; fi
  RUNS="1000000:gpu-pinned:1:1:11:480:1" SUB_EXTRA="--infer triton-grpc$K --triton-url localhost:$GRPC" TAG_SUFFIX=_ngc-grpc$T$SFX bash step3b_live.sbatch
  RUNS="1000000:gpu-pinned:1:1:11:480:1" SUB_EXTRA="--infer triton-http$K --triton-url localhost:$HTTP" TAG_SUFFIX=_ngc-http$T$SFX bash step3b_live.sbatch
done

kill $SRV; wait $SRV 2>/dev/null
echo "== done"
