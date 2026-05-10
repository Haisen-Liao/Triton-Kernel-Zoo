import torch
import pytest
from kernels.flash_attention import triton_flash_attn

@pytest.mark.parametrize("Z, H, N_CTX, D_HEAD", [(1, 2, 1024, 64), (4, 8, 2048, 64)])
def test_flash_attn(Z, H, N_CTX, D_HEAD):
    torch.manual_seed(20)
    q = torch.randn((Z, H, N_CTX, D_HEAD), device="cuda", dtype=torch.float16)
    k = torch.randn((Z, H, N_CTX, D_HEAD), device="cuda", dtype=torch.float16)
    v = torch.randn((Z, H, N_CTX, D_HEAD), device="cuda", dtype=torch.float16)
    sm_scale = 0.5
    
    # Native Attention (Standard implementation)
    p = torch.matmul(q, k.transpose(2, 3)) * sm_scale
    p = torch.softmax(p.float(), dim=-1).half()
    ref_out = torch.matmul(p, v)
    
    # Triton FlashAttention
    tri_out = triton_flash_attn(q, k, v, sm_scale)
    
    torch.testing.assert_close(tri_out, ref_out, atol=2e-2, rtol=2e-2)
    print(f"\n[PASS] Z={Z}, H={H}, N={N_CTX}, D={D_HEAD}")