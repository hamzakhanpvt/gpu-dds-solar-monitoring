"""
Client side of Triton serving: a callable X -> predicted class, used by the
benchmark and by the live subscriber (--infer triton-http / triton-grpc, and the
same with -shm for CUDA shared memory).
X may be on the GPU (cupy) or host (numpy); the result comes back on the same
device so the rest of the pipeline is unchanged. Every step that serving adds
(device->host copy, request, response, host->device copy) is inside the call,
so its time minus the in-process time is the serving overhead.

shm="cuda": CUDA shared memory. The client allocates two GPU buffers once
(features in, classes out), exports them with CUDA IPC handles and registers
them with the server. Each request then carries only the buffer names: the
features stay on the GPU (one device-to-device copy into the input buffer), the
server reads them in place and writes the classes into the output buffer.
No 52 MB of data goes through the network stack. Needs the client and server on
the same node and GPU (true here: the server runs in a container on the job's GPU).
"""
import base64
import os

import numpy as np

MODEL = "solar_anomaly"
N_FEATURES = 13


class TritonInfer:
    def __init__(self, url, protocol="grpc", shm=None, max_rows=1_000_000):
        self.protocol, self.shm = protocol, shm
        self._bufs = []
        if protocol == "grpc":
            import tritonclient.grpc as tc
            big = 2 ** 31 - 1                       # 1M panels x 13 floats = 52 MB > 4 MB default
            self.cli = tc.InferenceServerClient(url=url, channel_args=[
                ("grpc.max_send_message_length", big), ("grpc.max_receive_message_length", big)])
        else:
            import tritonclient.http as tc
            self.cli = tc.InferenceServerClient(url=url, connection_timeout=120.0,
                                                network_timeout=120.0)
        self.tc = tc
        if shm == "cuda":
            self._setup_cuda_shm(max_rows)

    # ------------------------------------------------------------ CUDA shared memory
    def _setup_cuda_shm(self, max_rows):
        import cupy as cp
        self.cp = cp
        dev = cp.cuda.Device().id
        tag = f"{os.getpid()}_{self.protocol}"
        self.in_name, self.out_name = f"solar_X_{tag}", f"solar_C_{tag}"

        def ipc_buffer(name, nbytes, dtype, shape):
            # Own cudaMalloc (not CuPy's memory pool): an IPC handle always points at
            # the START of an allocation, so the buffer must be a whole allocation.
            ptr = cp.cuda.runtime.malloc(nbytes)
            mem = cp.cuda.UnownedMemory(ptr, nbytes, self)
            arr = cp.ndarray(shape, dtype, cp.cuda.MemoryPointer(mem, 0))
            handle = cp.cuda.runtime.ipcGetMemHandle(ptr)
            raw = base64.b64encode(bytes(handle))
            try:
                self.cli.unregister_cuda_shared_memory(name)
            except Exception:
                pass
            try:
                self.cli.register_cuda_shared_memory(name, raw, dev, nbytes)
            except TypeError:                         # some HTTP client versions want text, not bytes
                self.cli.register_cuda_shared_memory(name, raw.decode("ascii"), dev, nbytes)
            self._bufs.append((name, ptr))
            return arr

        self.x_buf = ipc_buffer(self.in_name, max_rows * N_FEATURES * 4, cp.float32, (max_rows, N_FEATURES))
        self.c_buf = ipc_buffer(self.out_name, max_rows * 4, cp.int32, (max_rows,))
        self.max_rows = max_rows

    def close(self):
        for name, ptr in self._bufs:
            try:
                self.cli.unregister_cuda_shared_memory(name)
            except Exception:
                pass
            try:
                self.cp.cuda.runtime.free(ptr)
            except Exception:
                pass
        self._bufs = []

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    # ------------------------------------------------------------ calls
    def ready(self):
        try:
            return self.cli.is_server_ready() and self.cli.is_model_ready(MODEL)
        except Exception:
            return False

    def __call__(self, X):
        if self.shm == "cuda":
            return self._call_cuda_shm(X)
        on_gpu = not isinstance(X, np.ndarray)
        Xh = X.get() if on_gpu else X
        Xh = np.ascontiguousarray(Xh, dtype=np.float32)
        tc = self.tc
        inp = tc.InferInput("X", list(Xh.shape), "FP32")
        if self.protocol == "grpc":
            inp.set_data_from_numpy(Xh)
            out = tc.InferRequestedOutput("CLASS")
        else:
            inp.set_data_from_numpy(Xh, binary_data=True)
            out = tc.InferRequestedOutput("CLASS", binary_data=True)
        y = self.cli.infer(MODEL, [inp], outputs=[out]).as_numpy("CLASS").astype(np.int64)
        if on_gpu:
            import cupy as cp
            return cp.asarray(y)
        return y

    def _call_cuda_shm(self, X):
        cp, tc = self.cp, self.tc
        n = X.shape[0]
        assert n <= self.max_rows, f"{n} rows > shared buffer ({self.max_rows})"
        self.x_buf[:n] = cp.asarray(X, dtype=cp.float32)        # device-to-device (host-to-device if numpy)
        cp.cuda.get_current_stream().synchronize()              # data in place before the server reads it
        inp = tc.InferInput("X", [n, N_FEATURES], "FP32")
        inp.set_shared_memory(self.in_name, n * N_FEATURES * 4)
        if self.protocol == "grpc":
            out = tc.InferRequestedOutput("CLASS")
        else:
            out = tc.InferRequestedOutput("CLASS", binary_data=True)
        out.set_shared_memory(self.out_name, n * 4)
        self.cli.infer(MODEL, [inp], outputs=[out])              # returns after the server wrote CLASS
        y = self.c_buf[:n].astype(cp.int64)                      # copy out of the shared buffer
        return y if not isinstance(X, np.ndarray) else y.get()
