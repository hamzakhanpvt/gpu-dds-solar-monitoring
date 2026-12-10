"""
Export the trained anomaly MLP (models/anomaly.npz) to ONNX and build a model
repository for NVIDIA's official Triton Inference Server container (NGC), the
serving runtime inside NVIDIA NIM.

The ONNX graph does exactly what MLP.predict does, so the server is a drop-in
replacement for the PyTriton server (same model name, same tensors):
    X (float32, [n, 13])  ->  (X - mu) / sd  ->  [MatMul + Add + ReLU] x L  ->  ArgMax  ->  CLASS (int32, [n])

Output folder (default triton_repo/):
    triton_repo/solar_anomaly/config.pbtxt
    triton_repo/solar_anomaly/1/model.onnx

Checks: onnx.checker, then the ONNX graph is executed with ONNX's reference
evaluator on real test features and must give the same classes as the numpy MLP.

Needs: numpy, onnx  (pip install onnx)
Usage: python export_onnx.py [--models models] [--data data] [--repo triton_repo]
"""
import argparse
import os

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from mlp import MLP

NAME = "solar_anomaly"
CONFIG = """name: "solar_anomaly"
backend: "onnxruntime"
max_batch_size: 0
input [ {{ name: "X" data_type: TYPE_FP32 dims: [ -1, {nf} ] }} ]
output [ {{ name: "CLASS" data_type: TYPE_INT32 dims: [ -1 ] }} ]
instance_group [ {{ count: 1 kind: KIND_GPU }} ]
"""


def build(m):
    f32 = lambda a: np.ascontiguousarray(np.asarray(a, dtype=np.float32))
    inits = [numpy_helper.from_array(f32(m.mu), "mu"), numpy_helper.from_array(f32(m.sd), "sd")]
    nodes = [helper.make_node("Sub", ["X", "mu"], ["xc"]),
             helper.make_node("Div", ["xc", "sd"], ["h0"])]
    h, L = "h0", len(m.W)
    for k in range(L):
        inits += [numpy_helper.from_array(f32(m.W[k]), f"W{k}"), numpy_helper.from_array(f32(m.b[k]), f"b{k}")]
        nodes += [helper.make_node("MatMul", [h, f"W{k}"], [f"mm{k}"]),
                  helper.make_node("Add", [f"mm{k}", f"b{k}"], [f"z{k}"])]
        h = f"z{k}"
        if k < L - 1:
            nodes.append(helper.make_node("Relu", [h], [f"h{k + 1}"]))
            h = f"h{k + 1}"
    nodes += [helper.make_node("ArgMax", [h], ["idx"], axis=1, keepdims=0),   # first max on ties, like numpy
              helper.make_node("Cast", ["idx"], ["CLASS"], to=TensorProto.INT32)]
    nf = m.sizes[0]
    graph = helper.make_graph(
        nodes, NAME,
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, ["n", nf])],
        [helper.make_tensor_value_info("CLASS", TensorProto.INT32, ["n"])],
        initializer=inits)
    model = helper.make_model(graph, producer_name="coe509-export",
                              opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8          # readable by the ONNX Runtime inside Triton 24.08
    onnx.checker.check_model(model)
    return model, nf


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--models", default="models")
    a.add_argument("--data", default="data")
    a.add_argument("--repo", default="triton_repo")
    a.add_argument("--check-rows", type=int, default=20000)
    args = a.parse_args()

    m = MLP.load(os.path.join(args.models, "anomaly.npz"), np)
    assert m.task == "clf", "expected the anomaly classifier"
    model, nf = build(m)
    d = os.path.join(args.repo, NAME, "1")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, "model.onnx")
    onnx.save(model, path)
    with open(os.path.join(args.repo, NAME, "config.pbtxt"), "w") as fh:
        fh.write(CONFIG.format(nf=nf))
    print(f"saved {path} ({os.path.getsize(path) / 1e3:.1f} kB), layers {m.sizes}, opset 17, IR 8")

    # same classes as the numpy model?
    try:
        X = np.load(os.path.join(args.data, "anomaly.npz"))["test_X"][:args.check_rows].astype(np.float32)
        src = "test features"
    except Exception:
        X = np.random.default_rng(0).normal(1.0, 0.3, (args.check_rows, nf)).astype(np.float32)
        src = "random features (test data not found)"
    from onnx.reference import ReferenceEvaluator
    y_onnx = ReferenceEvaluator(model).run(None, {"X": X})[0]
    y_ref = m.predict(X).astype(np.int32)
    same = float((y_onnx == y_ref).mean())
    print(f"check on {len(X):,} {src}: {100 * same:.4f} % identical classes "
          f"({'OK' if same == 1.0 else 'MISMATCH'})")
    print(f"config: {os.path.join(args.repo, NAME, 'config.pbtxt')}")


if __name__ == "__main__":
    main()
