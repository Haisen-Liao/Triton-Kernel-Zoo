import torch
import pytest
from kernels.layernorm import triton_layernorm

# Test various matrix shapes, especially edge cases where N is not a power of 2
@pytest.mark.parametrize("M, N", [
    (1024, 1024),  # Standard square shape
    (1823, 781),   # Odd dimensions
    (256, 4000),   # Rectangular shape
])
def test_layernorm(M, N):
    # Set manual seed to ensure reproducibility
    torch.manual_seed(0)
    
    # 1. Initialize random test data
    x = torch.randn(M, N, device='cuda', dtype=torch.float32)
    weight = torch.rand(N, device='cuda', dtype=torch.float32)
    bias = torch.randn(N, device='cuda', dtype=torch.float32)
    eps = 1e-5
    
    # 2. Run native PyTorch LayerNorm (Ground Truth)
    y_torch = torch.nn.functional.layer_norm(x, (N,), weight=weight, bias=bias, eps=eps)
    
    # 3. Run our custom Triton LayerNorm
    y_triton = triton_layernorm(x, weight, bias, eps)
    
    # 4. Compare results allowing a tiny floating-point tolerance
    is_close = torch.allclose(y_torch, y_triton, atol=1e-3, rtol=1e-3)
    
    if is_close:
        print(f"\n[PASS] Shape ({M}, {N}) tested successfully!")
    else:
        # If it fails, print the maximum difference for easier debugging
        max_diff = torch.max(torch.abs(y_torch - y_triton))
        print(f"\n[FAIL] Shape ({M}, {N}) failed! Max diff: {max_diff}")
        
    assert is_close