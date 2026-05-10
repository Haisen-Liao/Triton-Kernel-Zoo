# Triton Kernel Zoo 🦖

This repository contains highly optimized custom CUDA kernels written in **OpenAI Triton**. The goal of this project is to implement fundamental Deep Learning operations from scratch and match or exceed the performance of official PyTorch implementations.

All kernels are specifically auto-tuned and benchmarked on an **NVIDIA RTX 3090 (Ampere architecture)**.

## 🚀 Kernels Implemented

### 1. FlashAttention (Forward Pass)
A memory-efficient attention mechanism implemented with Online Softmax and Hardware-aligned 2D Tiling.
* **Optimization Highlights:** * Tiling and SRAM reuse to bypass the memory-bound nature of standard attention.
    * Strict fp16 Tensor Core alignment to avoid compiler assertions.
    * Aggressive auto-tuning space for `BLOCK_M`, `BLOCK_N`, and `num_stages`.
* **Performance:** Achieves ~36 TFLOPS on RTX 3090, perfectly matching the official `torch.nn.functional.scaled_dot_product_attention` heavily optimized C++ core.

![FlashAttention Performance](benchmarks/flash-attn-performance.png)

### 2. Matrix Multiplication (Matmul)
Compute-bound matrix multiplication optimized for maximum Tensor Core utilization.
* **Optimization Highlights:**
    * L2 Cache Swizzling (Grouped Program ID) for higher cache hit rates.
    * Software pipelining via Triton Autotuner.
* **Performance:** Sustains extreme TFLOPS across various matrix sizes, avoiding register spilling and significantly outperforming standard implementations at certain scales.

![Matmul Performance](benchmarks/matmul-performance.png)

### 3. Layer Normalization
Memory-bound normalization operation optimized for peak memory bandwidth.
* **Optimization Highlights:** Operator fusion (Mean, Variance, Scale, Shift fused into a single SRAM pass). Eliminates redundant HBM reads/writes.
* **Performance:** Reaches peak memory bandwidth, significantly outperforming native unoptimized PyTorch.

![LayerNorm Performance](benchmarks/layernorm-performance.png)

### 4. Fused Softmax
A memory-bound operation optimized using safe math and operator fusion.
* **Optimization Highlights:** Online max-reduction and exponential sum fused into a single block pass to prevent memory bandwidth bottlenecks.
* **Performance:** Consistently higher memory bandwidth utilization compared to native PyTorch.

![Softmax Performance](benchmarks/softmax-performance.png)

## 🛠️ Usage & Benchmarks

To run the tests and generate benchmark plots, ensure you have `torch`, `triton`, `pytest`, and `matplotlib` installed.

```bash
# Run tests
PYTHONPATH=. pytest tests/

# Run benchmarks
PYTHONPATH=. python benchmarks/benchmark_flash_attention.py