#!/usr/bin/env bash
set -euo pipefail
kb-eval info
cat << 'EOF' > /workspace/model_new.py
import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def custom_opt_kernel(x_ptr, y_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.maximum(x, 0.0)
    tl.store(y_ptr + offsets, y, mask=mask)

class ModelNew(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.empty_like(x)
        n = x.numel()
        grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
        custom_opt_kernel[grid](x, y, n, BLOCK_SIZE=2048, num_warps=8)
        return y
EOF
kb-eval bench /workspace/model_new.py || true
