#!/bin/bash
#SBATCH -J solar-step0
#SBATCH -p RTX3090
#SBATCH --gres=gpu:2            # 2 GPUs so the P2P check is meaningful
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH -o step0_%j.out

source ~/miniconda3/etc/profile.d/conda.sh   # adjust to your conda path
conda activate solar

echo "== Node: $(hostname)  arch: $(uname -m)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
echo "== GPU topology (PCIe / NVLink between GPUs)"
nvidia-smi topo -m
echo "== Network interconnect (InfiniBand present?)"
(command -v ibstat >/dev/null && ibstat | grep -E "CA '|Rate|State") || echo "ibstat not available"
lspci 2>/dev/null | grep -iE "mellanox|infiniband" || echo "no Mellanox/IB device listed"
echo
python step0_gpu_transfer_bench.py
