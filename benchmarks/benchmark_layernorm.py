import matplotlib
matplotlib.use('Agg') # Prevent headless server deadlock

import torch
import triton
import triton.testing
from kernels.layernorm import triton_layernorm

@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=['N'],  # X-axis: Number of columns (Hidden dimension)
        x_vals=[512 * i for i in range(2, 32)],  # Testing sizes from 1024 to 15872
        line_arg='provider',
        line_vals=['torch', 'triton'],
        line_names=['Native PyTorch', 'Custom Triton'],
        styles=[('blue', '-'), ('green', '-')],
        ylabel='Memory Bandwidth (GB/s)',
        plot_name='layernorm-performance',
        args={'M': 4096}  # Fix the number of rows (e.g., Batch Size * Sequence Length)
    )
)
def benchmark(M, N, provider):
    # 1. Initialize random test data and parameters
    x = torch.randn(M, N, device='cuda', dtype=torch.float32)
    weight = torch.rand(N, device='cuda', dtype=torch.float32)
    bias = torch.randn(N, device='cuda', dtype=torch.float32)
    eps = 1e-5
    
    quantiles = [0.5, 0.2, 0.8]
    
    # 2. Benchmarking execution
    if provider == 'torch':
        ms, min_ms, max_ms = triton.testing.do_bench(
            lambda: torch.nn.functional.layer_norm(x, (N,), weight=weight, bias=bias, eps=eps), 
            quantiles=quantiles
        )
    if provider == 'triton':
        ms, min_ms, max_ms = triton.testing.do_bench(
            lambda: triton_layernorm(x, weight, bias, eps), 
            quantiles=quantiles
        )
        
    # 3. Calculate Memory Bandwidth (GB/s)
    # Memory traffic calculation for LayerNorm:
    # - Read input `x`: M * N elements
    # - Read `weight`: N elements
    # - Read `bias`: N elements
    # - Write output `y`: M * N elements
    # Total elements = 2 * M * N + 2 * N
    # Each float32 element takes 4 bytes.
    def gbps(ms):
        total_bytes = (2 * M * N + 2 * N) * 4
        return total_bytes / (ms * 1e-3) / 1e9
    
    return gbps(ms), gbps(max_ms), gbps(min_ms)


if __name__ == '__main__':
    print("Starting LayerNorm Benchmark... (This may take 2-3 minutes due to JIT compilation)", flush=True)
    benchmark.run(show_plots=True, print_data=True, save_path='benchmarks/')