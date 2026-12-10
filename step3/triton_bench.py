"""
Step 3c benchmark: anomaly inference for n panels, three ways, same model:
  in-process GPU   (CuPy in the subscriber process; what step 3b used)
  in-process CPU   (numpy, same weights; reference if the server runs on CPU)
  Triton gRPC      (PyTriton server on the same node, GPU inference)
  Triton HTTP
Features are real test-set rows (data/anomaly.npz), tiled to n.
Reports median / p99 latency, the serving overhead (Triton - in-process), and
checks that Triton returns exactly the same classes.

Usage: python triton_bench.py --grpc localhost:18001 --http localhost:18000
"""
import argparse
import time

import numpy as np


def parse():
    a = argparse.ArgumentParser()
    a.add_argument("--grpc", default="localhost:18001")
    a.add_argument("--http", default="localhost:18000")
    a.add_argument("--models", default="models")
    a.add_argument("--data", default="data")
    a.add_argument("--sizes", default="10000,100000,1000000")
    a.add_argument("--reps", type=int, default=30)
    a.add_argument("--cudashm", action="store_true",
                   help="also test CUDA shared memory (GPU buffers registered with the server)")
    return a.parse_args()


def timeit(fn, reps, sync):
    for _ in range(3):
        fn(); sync()
    ts = []
    for _ in range(reps):
        t = time.perf_counter(); fn(); sync(); ts.append((time.perf_counter() - t) * 1e3)
    return np.array(ts)


def main():
    args = parse()
    import cupy as cp
    from mlp import MLP
    from triton_infer import TritonInfer
    sync = cp.cuda.Device().synchronize
    model = MLP.load(f"{args.models}/anomaly.npz", cp)
    model_cpu = MLP.load(f"{args.models}/anomaly.npz", np)
    base = np.load(f"{args.data}/anomaly.npz")["test_X"]
    clients = {"triton-grpc": TritonInfer(args.grpc, "grpc"), "triton-http": TritonInfer(args.http, "http")}
    if args.cudashm:
        nmax = max(int(s) for s in args.sizes.split(","))
        clients["grpc-cudashm"] = TritonInfer(args.grpc, "grpc", shm="cuda", max_rows=nmax)
        clients["http-cudashm"] = TritonInfer(args.http, "http", shm="cuda", max_rows=nmax)
    for k, c in clients.items():
        assert c.ready(), f"{k} server not ready"

    print(f"{'panels':>9} | {'method':<12} | {'median ms':>9} {'p99 ms':>8} | {'overhead vs GPU in-proc':>22} | same classes")
    print("-" * 84)
    for n in [int(s) for s in args.sizes.split(",")]:
        X = cp.asarray(np.tile(base, (n // len(base) + 1, 1))[:n])
        ref = model.predict(X)
        t_in = timeit(lambda: model.predict(X), args.reps, sync)
        print(f"{n:>9,} | {'in-proc GPU':<12} | {np.median(t_in):9.2f} {np.percentile(t_in, 99):8.2f} | "
              f"{'-':>22} | -")
        Xc = X.get()
        t_c = timeit(lambda: model_cpu.predict(Xc), max(5, args.reps // 3), lambda: None)
        print(f"{'':>9} | {'in-proc CPU':<12} | {np.median(t_c):9.2f} {np.percentile(t_c, 99):8.2f} | "
              f"{'(reference)':>22} | {bool((model_cpu.predict(Xc) == ref.get()).all())}")
        for k, c in clients.items():
            eq = float((c(X) == ref).mean())
            same = True if eq == 1.0 else f"{100 * eq:.4f}% equal"   # ONNX Runtime vs CuPy rounding can flip near-ties
            t = timeit(lambda: c(X), args.reps, sync)
            ov = np.median(t) - np.median(t_in)
            print(f"{'':>9} | {k:<12} | {np.median(t):9.2f} {np.percentile(t, 99):8.2f} | "
                  f"{ov:+12.2f} ms ({np.median(t) / np.median(t_in):5.1f}x) | {same}")
        mb = n * 13 * 4 / 1e6
        print(f"{'':>9} | request size {mb:.1f} MB of features + {n * 4 / 1e6:.1f} MB of classes back")
        print("-" * 84)
    # Release the CUDA shared-memory buffers in order (unregister from the server,
    # then free), then leave without Python's shutdown: with registered CUDA IPC
    # buffers the normal interpreter exit hung (job 47874 ran into its time limit).
    for c in clients.values():
        c.close()
    print("benchmark done", flush=True)


if __name__ == "__main__":
    import os
    import sys
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
