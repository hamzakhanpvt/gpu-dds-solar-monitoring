"""
Step 3c: serve the trained anomaly model with NVIDIA Triton Inference Server
(PyTriton = Triton bundled as a pip package; NIM microservices are built on
the same Triton server). Runs in the separate 'triton' conda environment.

Model "solar_anomaly":
  input  X      float32 [n, 13]   features of n panels (solar_features.py)
  output CLASS  int32   [n]       predicted class per panel
Inference runs on the GPU with CuPy (same MLP weights as in-process inference).

Usage: python triton_server.py --models models --http 18000 --grpc 18001 --metrics 18002
"""
import argparse
import os
import time

import numpy as np


def parse():
    a = argparse.ArgumentParser()
    a.add_argument("--models", default="models")
    a.add_argument("--http", type=int, default=18000)
    a.add_argument("--grpc", type=int, default=18001)
    a.add_argument("--metrics", type=int, default=18002)
    a.add_argument("--cpu", action="store_true", help="serve with numpy instead of cupy")
    return a.parse_args()


def main():
    args = parse()
    from mlp import MLP
    if args.cpu:
        xp = np
    else:
        import cupy as xp
        xp.ones(1).sum()                                  # CUDA init check
    model = MLP.load(os.path.join(args.models, "anomaly.npz"), xp)
    t = time.perf_counter()
    model.predict(xp.ones((1000, 13), xp.float32))        # compile kernels now
    print(f"[triton] model loaded on {'GPU' if xp is not np else 'CPU'}, "
          f"warm-up {time.perf_counter() - t:.1f} s", flush=True)

    from pytriton.model_config import ModelConfig, Tensor
    from pytriton.triton import Triton, TritonConfig

    def infer(requests):
        out = []
        for r in requests:
            X = xp.asarray(r["X"])
            y = model.predict(X).astype(xp.int32)
            out.append({"CLASS": y.get() if xp is not np else y})
        return out

    cfg = TritonConfig(http_port=args.http, grpc_port=args.grpc, metrics_port=args.metrics)
    with Triton(config=cfg) as triton:
        triton.bind(model_name="solar_anomaly", infer_func=infer,
                    inputs=[Tensor(name="X", dtype=np.float32, shape=(-1, 13))],
                    outputs=[Tensor(name="CLASS", dtype=np.int32, shape=(-1,))],
                    config=ModelConfig(batching=False))
        print(f"[triton] serving solar_anomaly  http:{args.http}  grpc:{args.grpc}", flush=True)
        triton.serve()


if __name__ == "__main__":
    main()
