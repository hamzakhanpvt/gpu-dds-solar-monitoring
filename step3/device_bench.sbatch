#!/bin/bash
#SBATCH -J solar-devbench
#SBATCH -p RTX3090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --exclude=jrcai01,jrcai10
#SBATCH -o device_bench_%j.out
# Same benchmark as on the desktop RTX 3050 and the Jetson Nano, here on an RTX 3090 node.
cd ~/solar_project/step3
mkdir -p results
~/.conda/envs/solar/bin/python device_bench.py --out results/device_bench_rtx3090_${SLURM_JOB_ID}.json
