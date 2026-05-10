# File path: kernels/fused_softmax.py
import torch
import triton
import triton.language as tl

@triton.jit
def softmax_kernel(
    output_ptr, input_ptr, 
    input_row_stride, output_row_stride,
    n_cols, 
    BLOCK_SIZE: tl.constexpr
):
    # 1. Get the row index for the current program instance
    row_idx = tl.program_id(0)
    
    # 2. Calculate the starting memory pointers for the current row
    row_start_ptr = input_ptr + row_idx * input_row_stride
    out_row_start_ptr = output_ptr + row_idx * output_row_stride
    
    # 3. Generate column offsets and set masks for out-of-bounds memory access
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < n_cols
    
    # 4. Core fused computation phase (HBM -> SRAM/Registers)
    # Load data from HBM, padding out-of-bounds elements with -inf
    row = tl.load(row_start_ptr + col_offsets, mask=mask, other=-float('inf'))
    
    # Compute safe softmax to prevent numerical overflow
    row_max = tl.max(row, axis=0)
    safe_row = row - row_max
    numerator = tl.exp(safe_row)
    denominator = tl.sum(numerator, axis=0)
    softmax_output = numerator / denominator
    
    # 5. Store the result back to HBM
    tl.store(out_row_start_ptr + col_offsets, softmax_output, mask=mask)

def triton_softmax(x: torch.Tensor) -> torch.Tensor:
    """
    Python wrapper function to launch the Triton kernel.
    """
    n_rows, n_cols = x.shape
    y = torch.empty_like(x)
    
    BLOCK_SIZE = triton.next_power_of_2(n_cols)
    
    num_warps = 4
    if BLOCK_SIZE >= 2048:
        num_warps = 8
    if BLOCK_SIZE >= 4096:
        num_warps = 16
        
    grid = (n_rows, )
    
    softmax_kernel[grid](
        y, x, 
        x.stride(0), y.stride(0), 
        n_cols, 
        num_warps=num_warps,
        BLOCK_SIZE=BLOCK_SIZE
    )
    
    return y