"""
Step 0 - First GPU measurement on the RTX 3090 node: how long does it take to
move one tick of solar telemetry (all N panels) from host memory to the GPU?

Compares, for N = 250 ... 100,000 panels (struct-of-arrays, 4 x float32/panel):
  1. pageable host memory  (conventional numpy array -> GPU)
  2. pinned host memory, synchronous copy
  3. pinned host memory, async copy on a CUDA stream + a small kernel
     (P = V * I and threshold check), i.e. the real per-tick work
Also prints GPU info and, if >1 GPU is visible, whether GPU peer-to-peer
(GPUDirect P2P) is available between them.

Run on a compute node:  python step0_gpu_transfer_bench.py
Needs:  pip install "cupy-cuda12x[ctk]" numpy   ([ctk] = CUDA headers for kernels)
"""
import time
import numpy as np
import cupy as cp

PANEL_COUNTS = [250, 1_000, 10_000, 100_000]
FIELDS = 4                     # voltage, current, power, status as float32
WARMUP, ITERS = 20, 300


def stats(ms):
    a = np.asarray(ms)
    return f"median {np.median(a):8.3f} ms | p99 {np.percentile(a, 99):8.3f} ms"


def gpu_info():
    n = cp.cuda.runtime.getDeviceCount()
    for i in range(n):
        p = cp.cuda.runtime.getDeviceProperties(i)
        print(f"GPU {i}: {p['name'].decode()} | {p['totalGlobalMem'] / 2**30:.1f} GiB")
    if n > 1:
        for i in range(n):
            for j in range(n):
                if i != j:
                    ok = cp.cuda.runtime.deviceCanAccessPeer(i, j)
                    print(f"  P2P GPU{i} -> GPU{j}: {'YES' if ok else 'no'}")
    else:
        print("  (only 1 GPU visible: request --gres=gpu:2 to test P2P)")
    print()


@cp.fuse()
def tick_kernel(v, i, p_thresh):
    # derived power and a simple low-power flag: placeholder for real analytics
    p = v * i
    return p, p < p_thresh


def bench(n):
    nbytes = n * FIELDS * 4
    stream = cp.cuda.Stream(non_blocking=True)
    d = cp.empty((FIELDS, n), dtype=cp.float32)

    pageable = np.random.rand(FIELDS, n).astype(np.float32)
    pin_mem = cp.cuda.alloc_pinned_memory(nbytes)
    pinned = np.frombuffer(pin_mem, np.float32, FIELDS * n).reshape(FIELDS, n)
    pinned[:] = pageable

    print(f"N = {n:>7,} panels | {nbytes / 1e3:9.1f} KB per tick", flush=True)

    def run(label, fn):
        # print each result as soon as it is measured, so one failure
        # does not hide the results that already succeeded
        try:
            for _ in range(WARMUP):
                fn()
            wall = []
            for _ in range(ITERS):
                t0 = time.perf_counter()
                fn()
                wall.append((time.perf_counter() - t0) * 1e3)
        except Exception as e:
            print(f"   {label:<24} FAILED: {type(e).__name__}: {e}", flush=True)
            return
        bw = nbytes / (np.median(wall) / 1e3) / 1e9
        print(f"   {label:<24} {stats(wall)} | ~{bw:6.2f} GB/s", flush=True)

    def copy_pageable():
        d.set(pageable)
        cp.cuda.Device().synchronize()

    def copy_pinned_sync():
        d.set(pinned)
        cp.cuda.Device().synchronize()

    def copy_pinned_async_plus_kernel():
        with stream:
            d.set(pinned, stream=stream)
            p, flag = tick_kernel(d[0], d[1], cp.float32(50.0))
            n_low = flag.sum()
        stream.synchronize()
        return int(n_low)

    run("pageable copy", copy_pageable)
    run("pinned copy", copy_pinned_sync)
    run("pinned async + kernel", copy_pinned_async_plus_kernel)
    print()


if __name__ == "__main__":
    gpu_info()
    for n in PANEL_COUNTS:
        bench(n)
