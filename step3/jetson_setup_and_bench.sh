#!/bin/bash
# COE509 - Jetson Nano edge tier: set up and run the device benchmark.
# Run in the folder that holds device_bench.py and the other files:
#   bash jetson_setup_and_bench.sh check     # 1. what is installed (safe, changes nothing)
#   bash jetson_setup_and_bench.sh install   # 2. numpy >= 1.17 and CuPy for CUDA 10.2 (user install)
#   bash jetson_setup_and_bench.sh bench     # 3. max performance mode + benchmark
set -u
cd "$(dirname "$0")"
PY=python3

check() {
  echo "== board";   cat /proc/device-tree/model 2>/dev/null; echo
  echo "== L4T";     head -1 /etc/nv_tegra_release 2>/dev/null
  echo "== OS";      lsb_release -ds 2>/dev/null; uname -m
  echo "== python";  $PY --version; $PY -m pip --version 2>/dev/null || echo "pip3 missing"
  echo "== CUDA";    ls -d /usr/local/cuda* 2>/dev/null; /usr/local/cuda/bin/nvcc --version 2>/dev/null | tail -1
  echo "== memory";  free -h
  echo "== disk";    df -h ~ | tail -1
  echo "== power";   sudo nvpmodel -q 2>/dev/null | head -2
  echo "== numpy";   $PY -c "import numpy; print(numpy.__version__)" 2>&1 | tail -1
  echo "== cupy";    $PY -c "import cupy as cp; print(cp.__version__, cp.cuda.runtime.getDeviceProperties(0)['name'])" 2>&1 | tail -1
  echo "== files";   ls device_bench.py live_analytics.py mlp.py solar_features.py solar_sim2.py models/anomaly.npz models/forecaster.npz
}

install() {
  sudo apt-get update && sudo apt-get install -y python3-pip
  $PY -m pip install --user --upgrade "pip<22"
  # numpy 1.19.5 is the last release for Python 3.6 with ready-made aarch64 wheels
  $PY -m pip install --user "numpy==1.19.5"
  # CuPy publishes Jetson (aarch64, CUDA 10.2) wheels on its own index; CuPy 10 is the last for Python 3.6
  if ! $PY -m pip install --user "cupy-cuda102<11" -f https://pip.cupy.dev/aarch64; then
    echo "!! ready-made CuPy wheel not found; building from source (60-90 min on a Nano)"
    export CUDA_PATH=/usr/local/cuda PATH=/usr/local/cuda/bin:$PATH
    $PY -m pip install --user "cupy<11"
  fi
  $PY -c "import numpy, cupy as cp; print('numpy', numpy.__version__, '| cupy', cp.__version__, '| sum', int(cp.arange(5).sum()))"
}

bench() {
  sudo nvpmodel -m 0 && sudo jetson_clocks          # MAXN (10 W), clocks fixed at maximum
  sudo nvpmodel -q | head -2
  # 4 GB shared by CPU and GPU: 10k and 100k on GPU+CPU first, then 1M on the GPU only
  $PY device_bench.py --panels 10000,100000 --out device_bench_jetson_small.json
  $PY device_bench.py --panels 1000000 --no-cpu --ticks 40 --out device_bench_jetson_1M.json \
     || echo "1M panels did not fit or failed: that is a result too (record the error)"
}

case "${1:-check}" in
  check) check ;;
  install) install ;;
  bench) bench ;;
  *) echo "usage: bash $0 check|install|bench" ;;
esac
