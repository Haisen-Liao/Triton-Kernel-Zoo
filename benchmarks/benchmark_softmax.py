# File path: benchmarks/benchmark_softmax.py
import matplotlib
matplotlib.use('Agg')
import torch
import triton
import triton.testing
from kernels.fused_softmax import triton_softmax

@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=['N'], 
        x_vals=[1024 * i for i in range(1, 16)], 
        line_arg='provider', 
        line_vals=['torch', 'triton'], 
        line_names=['Native PyTorch', 'Custom Triton'], 
        styles=[('blue', '-'), ('green', '-')], 
        ylabel='Memory Bandwidth (GB/s)', 
        plot_name='softmax-performance', 
        args={'M': 4096} 
    )
)
def benchmark(M, N, provider):
    print(f"正在测试 -> 矩阵列数 N: {N}, 算子: {provider}", flush=True)
    x = torch.randn(M, N, device='cuda', dtype=torch.float32)
    quantiles = [0.5, 0.2, 0.8]
    
    if provider == 'torch':
        ms, min_ms, max_ms = triton.testing.do_bench(lambda: torch.softmax(x, axis=-1), quantiles=quantiles)
    if provider == 'triton':
        ms, min_ms, max_ms = triton.testing.do_bench(lambda: triton_softmax(x), quantiles=quantiles)

    # Core Logic for Performance Calculation
    def gbps(ms):
        # Convert Bytes/millisecond to Gigabytes/second (GB/s)
        return (8 * M * N) / (ms * 1e-3) / 1e9

    return gbps(ms), gbps(max_ms), gbps(min_ms)

if __name__ == '__main__':
    benchmark.run(show_plots=True, print_data=True, save_path='benchmarks/')