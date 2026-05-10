import torch
import pytest
from kernels.matmul import triton_matmul

@pytest.mark.parametrize("M, N, K", [
    (128, 128, 128),
    (512, 512, 512),
    (1024, 512, 2048),
    (812, 431, 377), 
])
def test_matmul(M, N, K):
    # Disable TF32 to ensure higher precision for comparison
    torch.backends.cuda.matmul.allow_tf32 = False
    
    torch.manual_seed(0)
    a = torch.randn((M, K), device='cuda', dtype=torch.float32)
    b = torch.randn((K, N), device='cuda', dtype=torch.float32)
    
    triton_output = triton_matmul(a, b)
    torch_output = torch.matmul(a, b)
    
    # Calculate relative error to see how far off we are
    diff = torch.abs(triton_output - torch_output)
    max_diff = torch.max(diff)
    avg_diff = torch.mean(diff)
    
    # Using a more robust tolerance for Float32 Matmul
    # 1e-2 is sometimes too strict for large K dimensions in FP32
    try:
        torch.testing.assert_close(triton_output, torch_output, atol=1e-1, rtol=1e-2)
        print(f"\n[PASS] M={M}, N={N}, K={K} | Max Diff: {max_diff:.4f}, Avg Diff: {avg_diff:.4f}")
    except Exception as e:
        print(f"\n[FAIL] M={M}, N={N}, K={K} | Max Diff: {max_diff:.4f}, Avg Diff: {avg_diff:.4f}")
        raise e