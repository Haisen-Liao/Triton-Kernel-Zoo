import torch
import triton
import triton.language as tl

@triton.jit
def _layernorm_fwd_fused(
    X_ptr, Y_ptr,            # Pointers to input and output matrices
    W_ptr, B_ptr,            # Pointers to weight (gamma) and bias (beta) vectors
    stride_x_row, stride_y_row, # Strides to navigate through rows
    N, eps,                  # Number of columns and epsilon to prevent division by zero
    BLOCK_SIZE: tl.constexpr # Block size for the columns (must be a power of 2)
):
    # 1. Identify the current row being processed by this block
    row_idx = tl.program_id(0)
    
    # 2. Compute the memory address pointers for the current row
    X_row_ptr = X_ptr + row_idx * stride_x_row
    Y_row_ptr = Y_ptr + row_idx * stride_y_row
    
    # 3. Generate column indices and create a mask for bounds checking
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N
    
    # 4. Load a full row from HBM (VRAM) to SRAM. Pad out-of-bounds elements with 0.0.
    x = tl.load(X_row_ptr + cols, mask=mask, other=0.0)
    
    # 5. Compute the Mean.
    # Note: tl.sum includes the padded 0.0s, so we must divide by the actual number of elements (N).
    mean = tl.sum(x, axis=0) / N
    
    # 6. Compute the Variance.
    # We MUST apply the mask again. Otherwise, padded 0.0s would skew the variance calculation 
    # when subtracted by the mean.
    x_centered = tl.where(mask, x - mean, 0.0)
    var = tl.sum(x_centered * x_centered, axis=0) / N
    
    # 7. Compute the reciprocal standard deviation (1 / sqrt(var + eps))
    rstd = 1 / tl.sqrt(var + eps)
    
    # 8. Normalize the centered input
    x_hat = x_centered * rstd
    
    # 9. Load the learnable parameters (weight and bias), then scale and shift
    w = tl.load(W_ptr + cols, mask=mask)
    b = tl.load(B_ptr + cols, mask=mask)
    y = x_hat * w + b
    
    # 10. Store the final normalized result back to HBM
    tl.store(Y_row_ptr + cols, y, mask=mask)


# --- PyTorch Wrapper Interface ---
def triton_layernorm(x, weight, bias, eps=1e-5):
    # Get matrix dimensions
    M, N = x.shape
    
    # Allocate memory for the output
    y = torch.empty_like(x)
    
    # Calculate BLOCK_SIZE (find the next power of 2 that is >= N)
    BLOCK_SIZE = triton.next_power_of_2(N)
    
    # Grid definition: Assign one 1D grid block per row
    grid = (M,)
    
    # Launch the Triton Kernel
    _layernorm_fwd_fused[grid](
        x, y, 
        weight, bias,
        x.stride(0), y.stride(0),
        N, eps,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    
    return y