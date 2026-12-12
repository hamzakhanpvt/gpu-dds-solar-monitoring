# Results

Raw outputs of every experiment in the paper. Table and figure numbers refer to the paper; scripts are in `step0/` to `step3/`, and [docs/REPLICATION.md](../docs/REPLICATION.md) gives the command for each run.

Each DDS run writes one log per publisher (`_pub0.log` to `_pub3.log`) and, per subscriber, a log ending in a `SUMMARY` block (`_sub.log` / `_sub0.log`), a per-tick CSV (`_ticks.csv`) and per-tick results (`_results.jsonl`). Live-analytics runs also write minute rollups (`_rollups.jsonl`) and an analytics summary (`_analytics.json`). Files ending in `.out` are the Slurm job outputs; the number is the job ID.

Internal cluster node addresses in the logs are replaced with `<node-ip>`.

## Cluster (RTX 3090 nodes, Slurm)

| Folder / files | Paper item | What it is |
|---|---|---|
| `cluster/step0/step0_*.out` | Table II, Sec. III-C | GPUDirect P2P/RDMA check and pageable vs pinned copy times |
| `cluster/step2/results/N{1000…500000}_{cpu,gpu-pageable,gpu-pinned}_*` | Table VI, Fig. 2 | One node, 250 panels/msg, default QoS |
| `cluster/step2/results/N{250000,500000,1000000}_*` | Table VII | Search for the one-node limit |
| `cluster/step2/results/N1000000_*_ppg2500_tuned_rep{1,2,3}_*` | Tables VII, X; Sec. VI-H | 1,000,000 panels on one node, 2,500 panels/msg, tuned QoS, three repeats |
| `cluster/step2/repeats_summary.json` | Sec. VI-H | Mean ± s.d. of the repeated runs |
| `cluster/step2/step2_*.out` | Tables VI, VII | Slurm outputs of the single-node jobs |
| `cluster/step2/results_multi/N*_subs*`, `multi_*.out` | Sec. VI-B | First multi-node tests (250 and 2,500 panels/msg, one and two subscribers) |
| `cluster/step2/results_multi/r{1…8}_*` | Table VIII | Across nodes, two runs each: 1,000,000 panels with pacing 0 / 150 / 400 ms, and 2,000,000 panels with two subscribers (r4, r8) |
| `cluster/step2/results_multi/rep_r{1,2,3}_*`, `repeats_multi_46753.out` | Sec. VI-H | 1,000,000 panels across nodes, 150 ms pacing, three repeats |
| `cluster/step2/results_multi/c2c_r{1…15}_N1000000_*`, `comm_followups_48604.out` | Fig. 3 | Five sending modes, three repeats each: no pacing (r1, r6, r11), 150 ms pacing (r2, r7, r12), DDS FlowController (r3, r8, r13), 16-bit + pacing (r4, r9, r14), 16-bit (r5, r10, r15) |
| `cluster/step2/results_multi/c2c_r{1…6}_N2000000_*`, `comm_followups_2M_48556.out` | Table IX | 2,000,000 panels over three nodes, 32-bit and 16-bit (`_f16`), three repeats each |
| `cluster/step2/results_v1/` | – | Early runs with the first subscriber version; not used in the paper |
| `cluster/step3/step3a_*.out`, `step3_results.txt` | Tables XI, XII | Training-data generation and training (GPU and CPU) |
| `cluster/step3/repeats_train_46754.out` | Tables XI, XII | Training with three seeds |
| `cluster/step3/results/N*_{cpu,gpu-pinned}_p1_x1[_rep*]_*`, `step3b_*.out`, `repeats_single_46751.out` | Tables XIII, XVII; Fig. 6 | Full system with models in the loop (live view and panel-to-screen times), GPU vs CPU, three repeats at 1,000,000 panels |
| `cluster/step3/results/N100000_gpu-pinned_p0.1_x100_*` | Sec. VI-D | A full simulated day at 100,000 panels, run faster than real time (one tick every 0.1 s), used to score the live forecasts |
| `cluster/step3/results/*_triton-{http,grpc}*`, `triton_server_*.log`, `step3c_*.out`, `repeats_triton_46752.out` | Fig. 5 | Model served by PyTriton |
| `cluster/step3/results/*_ngc-{http,grpc}*`, `triton_ngc_server_*.log`, `step3d_*.out` | Table XVI, Fig. 5 | Model served by NVIDIA's Triton container 24.08 (ONNX Runtime), with and without CUDA shared memory |
| `cluster/step3/repeats_summary*.json`, `cluster/step3/results/repeats_summary*.json` | Sec. VI-H | Mean ± s.d. of the repeated runs (in process, NGC, NGC + CUDA shared memory) |
| `cluster/step3/results/device_bench_rtx3090_*.json`, `device_bench_*.out` | Table XIV, Fig. 4 | Analytics benchmark without DDS, RTX 3090 and its CPU |

## Laptop (RTX 3050 Laptop GPU, Windows 11)

| Folder / files | Paper item | What it is |
|---|---|---|
| `cluster/step3/results_desktop/device_bench_Rauf-PC.json` | Table XIV, Fig. 4 | Analytics benchmark on the laptop GPU and CPU |
| `cluster/step3/results_desktop/results/N100000_*` | Sec. VI-E | Full DDS system on the laptop, 100,000 panels |

## Edge boards

| Folder / files | Paper item | What it is |
|---|---|---|
| `jetson_nano/device_bench_jetson_*.json` | Table XIV, Fig. 4 | Analytics benchmark on the Jetson Nano (10k, 100k and 1M panels) |
| `jetson_orin_nano/device_bench_orin.*` | Table XIV, Fig. 4 | Analytics benchmark on the Jetson Orin Nano |
| `jetson_orin_nano/live/` | Table XV | Whole pipeline on one Orin Nano, 100,000 and 1,000,000 panels (`jetson_*` = publisher logs, `orin_*` = subscriber) |
