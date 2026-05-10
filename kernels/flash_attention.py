import torch
import triton
import triton.language as tl

# ---------------------------------------------------------------------------
# STABLE AUTOTUNE CONFIGURATION FOR AMPERE GPUs
# ---------------------------------------------------------------------------
@triton.autotune(
    configs=[
        triton.Config({'BLOCK_M': 128, 'BLOCK_N': 64, 'num_warps': 4, 'num_stages': 2}),
        triton.Config({'BLOCK_M': 64, 'BLOCK_N': 64, 'num_warps': 4, 'num_stages': 2}),
        triton.Config({'BLOCK_M': 128, 'BLOCK_N': 32, 'num_warps': 4, 'num_stages': 2}),
        triton.Config({'BLOCK_M': 128, 'BLOCK_N': 128, 'num_warps': 8, 'num_stages': 2}),
    ],
    key=['N_CTX', 'BLOCK_DMODEL'],
)
@triton.jit
def _flash_attn_fwd_kernel(
    Q, K, V, sm_scale,
    Out,
    stride_qz, stride_qh, stride_qm, stride_qk,
    stride_kz, stride_kh, stride_kn, stride_kk,
    stride_vz, stride_vh, stride_vn, stride_vk,
    stride_oz, stride_oh, stride_om, stride_on,
    Z, H, N_CTX,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
):
    # -- 1. Calculate Program Offsets --
    # Each program handles a block of rows (BLOCK_M) for a specific Batch and Head
    start_m = tl.program_id(0)
    off_hz = tl.program_id(1)
    
    # -- 2. Define Iteration Offsets --
    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_DMODEL)
    
    # -- 3. Initialize Memory Pointers --
    # We use [None, :] and [:, None] to create 2D broadcast masks
    q_ptrs = Q + off_hz * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qk
    
    # Pre-transpose K pointers to avoid compiler issues with tl.trans() in dot()
    # K is [Z, H, N_CTX, DMODEL], we want to load tiles of [DMODEL, BLOCK_N]
    kt_ptrs = K + off_hz * stride_kh + offs_d[:, None] * stride_kk + offs_n[None, :] * stride_kn
    
    v_ptrs = V + off_hz * stride_vh + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vk
    o_ptrs = Out + off_hz * stride_oh + offs_m[:, None] * stride_om + offs_d[None, :] * stride_on

    # -- 4. Softmax and Accumulator Workspace --
    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float('inf')
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_DMODEL], dtype=tl.float32)

    # -- 5. Load Query Tile --
    # Cast to float16 explicitly to ensure Tensor Core compatibility
    q = tl.load(q_ptrs).to(tl.float16)

    # -- 6. The Tiling Loop (Moving along the Sequence Length) --
    for start_n in range(0, N_CTX, BLOCK_N):
        # Load Key Transposed tile [BLOCK_DMODEL, BLOCK_N]
        # and Value tile [BLOCK_N, BLOCK_DMODEL]
        kt = tl.load(kt_ptrs + start_n * stride_kn).to(tl.float16)
        v = tl.load(v_ptrs + start_n * stride_vn).to(tl.float16)
        
        # -- Step A: Compute Q @ K.T --
        # Result qk is [BLOCK_M, BLOCK_N]
        qk = tl.dot(q, kt)
        qk *= sm_scale
        
        # -- Step B: Online Softmax Update --
        m_ij = tl.max(qk, 1)
        p = tl.exp(qk - m_ij[:, None])
        l_ij = tl.sum(p, 1)
        
        m_next = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_next)
        beta = tl.exp(m_ij - m_next)
        
        # -- Step C: Rescale Accumulator and Accumulate P @ V --
        acc *= alpha[:, None]
        p_beta = (p * beta[:, None]).to(tl.float16)
        
        # Standard dot accumulation: acc = P_scaled @ V + acc
        acc = tl.dot(p_beta, v, acc)
        
        # -- Step D: Update metadata --
        l_i = l_i * alpha + l_ij * beta
        m_i = m_next

    # -- 7. Normalization and Write-back --
    acc = acc / l_i[:, None]
    tl.store(o_ptrs, acc.to(tl.float16))

def triton_flash_attn(q, k, v, sm_scale):
    # Ensure memory is contiguous to prevent stride-based misalignments
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    M, H, N_CTX, D_MODEL = q.shape
    
    # Assert hardware-level minimums
    if D_MODEL % 16 != 0:
        raise ValueError("D_MODEL must be a multiple of 16 for Tensor Cores.")
    
    o = torch.empty_like(q)
    
    # Grid definition for Autotuner
    grid = lambda META: (
        triton.cdiv(N_CTX, META['BLOCK_M']), 
        M * H
    )
    
    _flash_attn_fwd_kernel[grid](
        q, k, v, sm_scale,
        o,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        o.stride(0), o.stride(1), o.stride(2), o.stride(3),
        M, H, N_CTX,
        BLOCK_DMODEL=D_MODEL,
    )
    return o