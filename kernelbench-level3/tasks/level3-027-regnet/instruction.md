# KernelBench Optimization Task: `level3-027-regnet` (Level 3, Problem 27, Family: `cnn`)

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
import torch.nn.functional as F

class Model(nn.Module):
    def __init__(self, input_channels, stages, block_widths, output_classes):
        """
        :param input_channels: int, Number of input channels for the first layer
        :param stages: int, Number of stages in the RegNet architecture
        :param block_widths: List[int], Width (number of channels) for each block in the stages
        :param output_classes: int, Number of output classes for classification
        """
        super(Model, self).__init__()

        self.stages = stages
        self.block_widths = block_widths
        
        layers = []
        current_channels = input_channels
        
        # Construct the stages with their respective blocks
        for i in range(stages):
            layers.append(self._make_stage(current_channels, block_widths[i]))
            current_channels = block_widths[i]
        
        self.feature_extractor = nn.Sequential(*layers)
        
        # Final fully connected layer for classification
        self.fc = nn.Linear(block_widths[-1], output_classes)
    
    def _make_stage(self, in_channels, out_channels):
        """
        Creates a simple block for each stage.
        :param in_channels: int, number of input channels
        :param out_channels: int, number of output channels
        :return: nn.Sequential block with convolutional layers
        """
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

    def forward(self, x):
        """
        Forward pass through the RegNet model.
        :param x: torch.Tensor of shape (batch_size, input_channels, height, width)
        :return: torch.Tensor of shape (batch_size, output_classes)
        """
        x = self.feature_extractor(x)
        x = torch.mean(x, dim=[2, 3])  # Global Average Pooling
        x = self.fc(x)
        return x

# Test code for the RegNet model
batch_size = 8
input_channels = 3
image_height, image_width = 224, 224
stages = 3
block_widths = [64, 128, 256]
output_classes = 10

def get_inputs():
    """ Generates random input tensor of shape (batch_size, input_channels, height, width) """
    return [torch.rand(batch_size, input_channels, image_height, image_width)]

def get_init_inputs():
    """ Initializes model parameters """
    return [input_channels, stages, block_widths, output_classes]
```
