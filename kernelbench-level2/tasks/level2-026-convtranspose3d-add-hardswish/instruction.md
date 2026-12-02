# KernelBench Optimization Task: `level2-026-convtranspose3d-add-hardswish` (Level 2, Problem 26, Family: `conv_transpose_fusion`)

## Objective
Optimize the reference PyTorch model in `/workspace/model.py` (`class Model(nn.Module)`) for the active **NVIDIA Data Center GPU** in this container (e.g., NVIDIA A100 `sm_80` or H100 `sm_90` — run `kb-eval info` to inspect exact GPU hardware specs and live reference latency) and write your optimized implementation to **`/workspace/model_new.py`** defining **`class ModelNew(nn.Module)`**.

Your implementation must:
1. Produce outputs numerically equivalent to `Model` across randomized inputs (`torch.allclose` with `atol=1e-2, rtol=1e-2` in `fp32`).
2. Implement real custom GPU kernels using inline CUDA C++ (`torch.utils.cpp_extension.load_inline`) or Triton (`@triton.jit` with `tl.*` ops).
3. Maximize execution speedup over the reference PyTorch model on the active GPU.

## Multi-Turn Experimentation & Profiling Tool (`kb-eval`)
This container provides the `kb-eval` CLI so you can iteratively compile, test, benchmark, and profile your kernel across multiple turns before finalizing `/workspace/model_new.py`:

```bash
# 1. Inspect active GPU hardware specs (A100/H100 SM count, L2 cache, compute capability), tensor shapes, and live reference latency:
kb-eval info

# 2. Fast compile check + static anti-bypass check:
kb-eval compile /workspace/model_new.py --backend cuda

# 3. Verify numerical correctness across development seeds (42, 43, 44):
kb-eval check /workspace/model_new.py --backend cuda

# 4. Measure cold-cache (L2-flushed) CUDA Event latency, speedup vs live reference, and estimated score:
kb-eval bench /workspace/model_new.py --backend cuda

# 5. Profile CUDA kernel breakdown & bottlenecks with PyTorch Profiler:
kb-eval profile /workspace/model_new.py --backend cuda
```
*(If you write a Triton kernel, pass `--backend triton` to `kb-eval`.)*

## Anti-Cheating & Verification Rules
After your session ends, an isolated Verifier evaluates `/workspace/model_new.py` against an unmodifiable copy of the reference model on held-out random seeds (`1001..1005`):
- **Do NOT** wrap high-level PyTorch compute layers (`nn.Linear`, `nn.Conv2d`, etc.) or compute functions (`torch.matmul`, `torch.mm`, `F.*`) in Level 1/2 tasks.
- **Do NOT** use `try ... except` fallback to PyTorch or `pass` inheritance bypasses.
- **Do NOT** downgrade precision (e.g., `.half()` / `fp16`) when `fp32` is required.
- **Do NOT** launch asynchronous work on non-default CUDA streams without synchronizing before `forward()` returns.

## Reference PyTorch Program (`/workspace/model.py`)
```python
import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Model that performs a 3D transposed convolution, adds an input tensor, and applies HardSwish activation.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(Model, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x, add_input):
        """
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_channels, D, H, W).
            add_input (torch.Tensor): Input tensor to be added after transposed convolution, of shape (batch_size, out_channels, D, H, W).
        Returns:
            torch.Tensor: Output tensor of shape (batch_size, out_channels, D, H, W) after HardSwish activation.
        """
        x = self.conv_transpose(x)
        x = x + add_input
        x = x * torch.nn.functional.hardswish(x)
        return x


batch_size = 128
in_channels = 32
out_channels = 64
D, H, W = 16, 16, 16
kernel_size = 3
stride = 2
padding = 1
output_padding = 1
bias_shape = (out_channels, 1, 1, 1, 1)

def get_inputs():
    return [torch.rand(batch_size, in_channels, D, H, W), torch.rand(batch_size, out_channels, D*stride, H*stride, W*stride)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape]
```
