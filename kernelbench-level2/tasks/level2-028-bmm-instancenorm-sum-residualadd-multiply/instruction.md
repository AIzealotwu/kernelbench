# KernelBench Optimization Task: `level2-028-bmm-instancenorm-sum-residualadd-multiply` (Level 2, Problem 28, Family: `bmm_fusion`)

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
    Model that performs a batch matrix multiplication, instance normalization, summation, residual addition, and multiplication.
    """
    def __init__(self, in_features, out_features, eps=1e-5, momentum=0.1):
        super(Model, self).__init__()
        self.bmm = nn.Linear(in_features, out_features)
        self.instance_norm = nn.InstanceNorm2d(out_features, eps=eps, momentum=momentum)

    def forward(self, x, y):
        """
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_features).
            y (torch.Tensor): Input tensor of shape (batch_size, out_features).

        Returns:
            torch.Tensor: Output tensor of shape (batch_size, out_features).
        """
        x = self.bmm(x)
        x = self.instance_norm(x.unsqueeze(1).unsqueeze(1)).squeeze(1).squeeze(1)
        x = x + y
        x = x * y
        return x

batch_size = 1024  # Increased batch size
in_features = 8192  # Increased input features
out_features = 8192  # Increased output features

def get_inputs():
    return [torch.rand(batch_size, in_features), torch.rand(batch_size, out_features)]

def get_init_inputs():
    return [in_features, out_features]
```
