# File path: tests/test_softmax.py
import torch
import pytest
from kernels.fused_softmax import triton_softmax

@pytest.mark.parametrize("n_rows, n_cols", [
    (1024, 1024), 
    (1823, 781), 
    (2000, 2048), 
    (256, 4000)
])
def test_softmax(n_rows, n_cols):
    # 1. Generate a random input tensor on the GPU
    torch.manual_seed(0)
    x = torch.randn(n_rows, n_cols, device='cuda', dtype=torch.float32)
    
    # 2. Native PyTorch ground truth
    y_torch = torch.softmax(x, axis=1)
    
    # 3. Custom Triton implementation
    y_triton = triton_softmax(x)
    
    # 4. Precision validation
    try:
        torch.testing.assert_close(y_triton, y_torch, atol=1e-4, rtol=1e-4)
        print(f"\n[PASS] Shape ({n_rows}, {n_cols}) tested successfully!")
    except AssertionError as e:
        pytest.fail(f"Precision validation failed: {e}")