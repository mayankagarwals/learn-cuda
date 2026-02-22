import math
import sys
from pathlib import Path
import pandas as pd
import torch
import torch.utils.cpp_extension
import cuda.bench

CURRENT_DIR = Path(__file__).parent

MY_KERNELS = [
    # "matmul_v0",
    "matmul_v1a",
    "matmul_v1b",
    # "matmul_v2a",
    # "matmul_v2b",
    # "matmul_v3",
    # "matmul_v4",
    # "matmul_v5",
    # "matmul_v6",
    # "matmul_v7a",
    # "matmul_v7b",
]

def get_module():
    print("Compiling kernels...")
    # Sm100a is for Blackwell. 
    # Ensure -gencode=arch=compute_100a,code=sm_100a is correct for local hardware.
    # Note: Torch might need CUDA 13.0+ to support sm_100a.
    module = torch.utils.cpp_extension.load(
        "module",
        sources=list(CURRENT_DIR.glob("matmul_v*.cu")) + [str(CURRENT_DIR / "matmul.cpp")],
        extra_cuda_cflags=[
            "-O3",
            "-lineinfo",
            "-Xptxas=-v",
            "-gencode=arch=compute_100a,code=sm_100a",
        ],
        extra_ldflags=["-lcuda"],
        verbose=True,
        is_python_module=False,
    )
    return torch.ops.my_matmul

def get_kernel(name: str):
    if name == "cublas":
        return torch.mm
    else:
        return getattr(get_module(), name)

def to_torch_stream(s, device):
    return torch.cuda.ExternalStream(stream_ptr=s.addressof(), device=device)

def torch_bench(state: cuda.bench.State) -> None:
    device = state.get_device()
    f = get_kernel(state.get_string("kernel"))
    M, N, K = state.get_int64("M"), state.get_int64("N"), state.get_int64("K")
    num_inputs = state.get_int64("num_inputs")

    stream = to_torch_stream(state.get_stream(), device)
    with torch.cuda.stream(stream):
        scale = K**-0.5
        A_ref = torch.randn(M, K, device=device).mul(scale).bfloat16()
        B_ref = torch.randn(N, K, device=device).mul(scale).bfloat16().T
        
        # Check correctness
        out_ref = torch.mm(A_ref.float(), B_ref.float()).bfloat16()
        out = f(A_ref, B_ref)
        torch.testing.assert_close(out, out_ref)

        inputs_list = []
        for _ in range(num_inputs):
            A = torch.randn(M, K, device=device).mul(scale).bfloat16()
            B = torch.randn(N, K, device=device).mul(scale).bfloat16().T
            inputs_list.append((A, B))

    def launcher(launch: cuda.bench.Launch) -> None:
        stream = to_torch_stream(launch.get_stream(), device)
        with torch.cuda.stream(stream):
            for A, B in inputs_list:
                f(A, B)

    state.exec(launcher, sync=True)

def benchmark(shape: str):
    M, N, K = map(int, shape.split(","))
    SOL = 2000
    min_latency_ms = 2 * M * N * K / (SOL * 1e12) * 1e3
    num_inputs = math.ceil(10 / min_latency_ms)

    kernels_list = ["cublas"] + MY_KERNELS
    
    bench = cuda.bench.register(torch_bench)
    bench.add_string_axis("kernel", kernels_list)
    bench.add_int64_axis("M", [M])
    bench.add_int64_axis("N", [N])
    bench.add_int64_axis("K", [K])
    bench.add_int64_axis("num_inputs", [num_inputs])

    result_path = "/tmp/result_local.csv"
    cuda.bench.run_all_benchmarks(["--csv", result_path])

    df = pd.read_csv(result_path)
    df["GPU Time (sec)"] /= num_inputs
    df["latency (us)"] = df["GPU Time (sec)"] * 1e6
    df["TFLOPS"] = 2 * M * N * K / df["GPU Time (sec)"] * 1e-12
    print(df[["kernel", "latency (us)", "TFLOPS"]].to_markdown(index=False))

if __name__ == "__main__":
    shape = sys.argv[1] if len(sys.argv) > 1 else "4096,4096,4096"
    benchmark(shape)
