# Reproducing the paper's tables and figures

All cluster jobs assume:

- the repository cloned to `~/solar_project`;
- a conda environment `solar` (`requirements-solar.txt`) at `~/.conda/envs/solar`;
- for the serving experiments, a conda environment `triton` (`requirements-triton.txt`) and a small venv `~/.venvs/onnx` (`requirements-onnx.txt`);
- `~/rti_license.dat` (your own RTI license file);
- a Slurm partition called `RTX3090` (change `#SBATCH -p` for another cluster).

Each DDS job uses its own domain ID (47, 48 or 49), so DDS jobs should not run on the same nodes at the same time. Results are written to `results/` (single node), `results_multi/` (multi-node) and the job's `.out` file. Each subscriber prints a `SUMMARY` block at the end of its log.

| Paper item | What it shows | How to reproduce | Time |
|---|---|---|---|
| Table I | Message rate and wire volume | `python step1/step1_data_rate_model.py` | seconds |
| Table II, Sec. III-C | GPUDirect check, pageable vs pinned copies | `cd step0 && sbatch step0_job.sbatch` | 5 min |
| Tables VI, VII, Fig. 2 | One node, 250 panels/msg, default QoS; search for the one-node limit | `cd step2 && sbatch step2_run.sbatch` (defaults); then e.g. `PANELS=1000000 PPG=2500 QOS=solar_batch_qos_tuned.xml sbatch step2_run.sbatch` | 45 min |
| Table X | Largest farm at each design step | the `step2_run.sbatch` runs above with `PPG` = 250 / 2500 and `QOS` = default / tuned | – |
| Table VIII, Fig. 3 | 1M panels across nodes: pacing, FlowController, 16-bit | `cd step2 && bash submit_comm_followups.sh` (job 1, 2 nodes, 3 repeats) | 1.5 h |
| Table IX | 2M panels over three nodes, 32-bit vs 16-bit | same script, job 2 (3 nodes) | 50 min |
| Clock correction | Offset of each node against the subscriber node | `sbatch -N 3 --nodelist=<pub>,<sub0>,<sub1> clock_check.sbatch`, then `python clock_correct.py "<pattern>" <ms> ...` | 5 min |
| Tables XI, XII | Forecast error and anomaly scores, offline test set | `cd step3 && sbatch step3a_train.sbatch` (or `bash submit_step3.sh`); three seeds: job 4 of `submit_repeats.sh` | 30 min |
| Table XIII | Full system on one RTX 3090 node, GPU vs CPU | `cd step3 && sbatch step3b_live.sbatch`; three repeats: `bash submit_repeats.sh`, then `python repeats_summary.py` | 1.5 h |
| Table XVI, Fig. 5 | Model serving: PyTriton and NVIDIA's Triton container, with and without CUDA shared memory | `sbatch step3c_triton.sbatch` (PyTriton); `apptainer pull containers/tritonserver_24.08.sif docker://nvcr.io/nvidia/tritonserver:24.08-py3`, then `sbatch step3d_triton_ngc.sbatch` and `SHM=1 sbatch step3d_triton_ngc.sbatch` | 2 h each |
| Table XVII, Fig. 6 | Panel to screen with the live view | `sbatch step3e_liveview.sbatch`; open the SSH tunnel it prints and keep `http://localhost:8765/` visible | 15 min |
| Table XIV, Fig. 4 | Same analytics on four devices (no DDS) | RTX 3090: `sbatch device_bench.sbatch`; laptop: `python device_bench.py`; Jetson Nano: `bash jetson_setup_and_bench.sh check / install / bench`; Orin: see below | 5–20 min |
| Laptop full system (Sec. VI-E) | 100k and 1M panels on an RTX 3050 laptop under Windows | `python step3/live_run_windows.py --panels 1000000 --mode gpu-pinned` | 10 min |
| Table XV | Whole pipeline on one Jetson Orin Nano | see below | 15 min |

## Jetson Orin Nano (Table XV and the Orin rows of Table XIV)

```bash
sudo nvpmodel -q                      # record the power mode
sudo jetson_clocks
python3 -m venv ~/solar_env && source ~/solar_env/bin/activate
pip install -r requirements-solar.txt # JetPack 6: cupy-cuda12x; if it fails, pip install cupy (builds from source)
export RTI_LICENSE_FILE=/path/to/rti_license.dat
cd step3                              # with models/ copied from the training run
python device_bench.py --out device_bench_orin.json

export SOLAR_DOMAIN=49 NDDS_DISCOVERY_PEERS="udpv4://127.0.0.1,shmem://"
mkdir -p results
for N in 100000 1000000; do
  python -u solar_live_sub.py --panels $N --ppg 2500 --qos solar_batch_qos_tuned.xml --mode gpu-pinned \
      --models models --period 1 --duration 420 --out results/orin_N${N}_ppg2500 > results/orin_N${N}_ppg2500_sub.log 2>&1 &
  sleep 5
  bash run_jetson_pubs.sh $N 300 127.0.0.1
  wait
  sed -n '/SUMMARY/,$p' results/orin_N${N}_ppg2500_sub.log
done
```

The raw files of the runs in the paper are in `results/jetson_orin_nano/` (benchmark JSON and log; live-run subscriber logs, per-tick CSVs, results, rollups and publisher logs).

## Notes

- **Repeats.** Headline settings were run three times, with GPU and CPU runs interleaved; the paper reports mean ± sample standard deviation.
- **Seeds.** The simulators and training use fixed seeds (`--seed`); results can differ in the last digit because of GPU floating-point order and cluster load.
- **Cross-node latency** depends on clock agreement between nodes; always measure the offsets (`clock_check.sbatch`) and correct (`clock_correct.py`). Screen latency needs no clock agreement.
- **License limit.** The RTI evaluation license allows six participants, which is why each experiment uses four publishers and at most two subscribers.
