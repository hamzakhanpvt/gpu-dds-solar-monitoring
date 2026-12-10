#!/bin/bash
#SBATCH -J solar-triton
#SBATCH -p RTX3090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --time=01:30:00      # REPS=3 needs ~1 h 05 min of live runs
#SBATCH -o step3c_%j.out
#
# Step 3c: Triton serving (PyTriton) of the anomaly model on the same node/GPU.
#   1. check CuPy on the GPU in the 'triton' environment
#   2. start the Triton server and wait until the model is ready
#   3. benchmark: in-process vs Triton gRPC vs Triton HTTP (10k / 100k / 1M panels)
#   4. live runs (1 s ticks, 480 s) with inference through Triton
#      (compare with step3b_44215.out, same settings with in-process inference)

TPY=$HOME/.conda/envs/triton/bin/python
PY=$HOME/.conda/envs/solar/bin/python
cd ~/solar_project/step3
mkdir -p results
B=$((18000 + (SLURM_JOB_ID % 300) * 3))          # job-specific ports (shared nodes)
HTTP=$B; GRPC=$((B + 1)); MET=$((B + 2))
echo "== node $(hostname)  $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1)  ports http $HTTP grpc $GRPC"

# CUDA libraries for CuPy 13 in the triton env: not every node has a system
# CUDA toolkit, so reuse NVIDIA's pip-packaged libraries (NVRTC, cuBLAS, ...)
# already installed in the solar env (by cupy-cuda12x[ctk]), plus any in the
# triton env itself. Same CUDA 12 major version, so CuPy 13 can load them.
NVLIB=$(ls -d $HOME/.conda/envs/triton/lib/python3.11/site-packages/nvidia/*/lib \
              $HOME/.conda/envs/solar/lib/python3.11/site-packages/nvidia/*/lib 2>/dev/null | tr '\n' ':')
echo "== CUDA library folders: ${NVLIB:-none found}"
TRI_LD="$HOME/.conda/envs/triton/lib:${NVLIB}${LD_LIBRARY_PATH}"

echo "== 1. CuPy check in the triton environment"
LD_LIBRARY_PATH="$TRI_LD" $TPY -c "import cupy as cp; a = cp.ones((256, 13), cp.float32); w = cp.ones((13, 64), cp.float32); print('   cupy', cp.__version__, 'matmul+relu ok:', float(cp.maximum(a @ w, 0).sum()))" || {
  echo "   CuPy failed in the triton environment -> serving on CPU instead (see error above)"; SRV_CPU="--cpu"; }

echo "== 2. starting Triton server"
# Triton's Python-backend helper needs libpython from the conda env, which the
# system linker does not search by default -> add it for the server only.
ls $HOME/.conda/envs/triton/lib/libpython3.11.so* >/dev/null 2>&1 || echo "   WARNING: libpython3.11.so not found in the triton env"
LD_LIBRARY_PATH="$TRI_LD" $TPY triton_server.py --models models --http $HTTP --grpc $GRPC --metrics $MET $SRV_CPU > results/triton_server_${SLURM_JOB_ID}.log 2>&1 &
SRV=$!
for i in $(seq 1 120); do
  $PY -c "from triton_infer import TritonInfer; import sys; sys.exit(0 if TritonInfer('localhost:$GRPC','grpc').ready() else 1)" 2>/dev/null && break
  sleep 2
done
grep "\[triton\]" results/triton_server_${SLURM_JOB_ID}.log
$PY -c "from triton_infer import TritonInfer; import sys; sys.exit(0 if TritonInfer('localhost:$GRPC','grpc').ready() else 1)" || {
  echo "   server did not become ready; last lines of its log:"; tail -30 results/triton_server_${SLURM_JOB_ID}.log; kill $SRV; exit 1; }

if [ "${BENCH:-1}" = 1 ]; then
  echo; echo "== 3. benchmark"
  $PY triton_bench.py --grpc localhost:$GRPC --http localhost:$HTTP
else
  echo; echo "== 3. benchmark skipped (BENCH=0)"
fi

echo; echo "== 4. live runs with Triton inference"
# REPS > 1: repeat both protocols, alternating gRPC / HTTP (tags get _rep1, _rep2, ...)
RUNS=${RUNS:-"1000000:gpu-pinned:1:1:11:480:1"}
REPS=${REPS:-1}
for i in $(seq 1 $REPS); do
  SFX=""; [ "$REPS" -gt 1 ] && SFX="_rep$i"
  RUNS="$RUNS" SUB_EXTRA="--infer triton-grpc --triton-url localhost:$GRPC" TAG_SUFFIX=_triton-grpc$SFX bash step3b_live.sbatch
  RUNS="1000000:gpu-pinned:1:1:11:480:1" SUB_EXTRA="--infer triton-http --triton-url localhost:$HTTP" TAG_SUFFIX=_triton-http$SFX bash step3b_live.sbatch
done

kill $SRV; wait $SRV 2>/dev/null
echo "== done"
