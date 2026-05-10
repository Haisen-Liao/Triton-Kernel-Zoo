import matplotlib
matplotlib.use('Agg')
import torch
import triton
import triton.testing
from kernels.flash_attention import triton_flash_attn

@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=['N_CTX'], 
        x_vals=[1024 * i for i in range(1, 9)],
        line_arg='provider',
        line_vals=['torch', 'triton'],
        line_names=['Standard Attention (Torch)', 'FlashAttention (Triton)'],
        styles=[('blue', '-'), ('green', '-')],
        ylabel='TFLOPS',
        plot_name='flash-attn-performance',
        args={'Z': 4, 'H': 8, 'D_HEAD': 64}
    )
)
def benchmark(Z, H, N_CTX, D_HEAD, provider):
    q = torch.randn((Z, H, N_CTX, D_HEAD), device="cuda", dtype=torch.float16)
    k = torch.randn((Z, H, N_CTX, D_HEAD), device="cuda", dtype=torch.float16)
    v = torch.randn((Z, H, N_CTX, D_HEAD), device="cuda", dtype=torch.float16)
    sm_scale = 0.125
    
    quantiles = [0.5, 0.2, 0.8] # Define the quantiles for median, min, and max
    
    if provider == 'torch':
        # FIXED: Added quantiles=quantiles here
        ms, min_ms, max_ms = triton.testing.do_bench(
            lambda: torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=False),
            quantiles=quantiles
        )
    if provider == 'triton':
        # FIXED: Added quantiles=quantiles here
        ms, min_ms, max_ms = triton.testing.do_bench(
            lambda: triton_flash_attn(q, k, v, sm_scale),
            quantiles=quantiles
        )
    
    # TFLOPS calculation
    tflops = lambda ms: 2 * Z * H * N_CTX * N_CTX * D_HEAD * 1e-12 / (ms * 1e-3)
    return tflops(ms), tflops(max_ms), tflops(min_ms)

if __name__ == '__main__':
    benchmark.run(show_plots=True, print_data=True, save_path='benchmarks/')