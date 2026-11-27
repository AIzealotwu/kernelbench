# KernelBench Optimization Task: `level3-007-googlenetinceptionv1` (Level 3, Problem 7, Family: `cnn`)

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

class InceptionModule(nn.Module):
    def __init__(self, in_channels, out_1x1, reduce_3x3, out_3x3, reduce_5x5, out_5x5, pool_proj):
        """
        :param in_channels: Number of input channels
        :param out_1x1: Number of output channels for the 1x1 convolution
        :param reduce_3x3: Number of output channels for the 1x1 reduction before 3x3 convolution
        :param out_3x3: Number of output channels for the 3x3 convolution
        :param reduce_5x5: Number of output channels for the 1x1 reduction before 5x5 convolution
        :param out_5x5: Number of output channels for the 5x5 convolution
        :param pool_proj: Number of output channels for the pooling projection
        """
        super(InceptionModule, self).__init__()
        
        # 1x1 convolution branch
        self.branch1x1 = nn.Conv2d(in_channels, out_1x1, kernel_size=1)
        
        # 3x3 convolution branch
        self.branch3x3 = nn.Sequential(
            nn.Conv2d(in_channels, reduce_3x3, kernel_size=1),
            nn.Conv2d(reduce_3x3, out_3x3, kernel_size=3, padding=1)
        )
        
        # 5x5 convolution branch
        self.branch5x5 = nn.Sequential(
            nn.Conv2d(in_channels, reduce_5x5, kernel_size=1),
            nn.Conv2d(reduce_5x5, out_5x5, kernel_size=5, padding=2)
        )
        
        # Max pooling branch
        self.branch_pool = nn.Sequential(
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1),
            nn.Conv2d(in_channels, pool_proj, kernel_size=1)
        )
    
    def forward(self, x):
        """
        :param x: Input tensor, shape (batch_size, in_channels, height, width)
        :return: Output tensor, shape (batch_size, out_channels, height, width)
        """
        branch1x1 = self.branch1x1(x)
        branch3x3 = self.branch3x3(x)
        branch5x5 = self.branch5x5(x)
        branch_pool = self.branch_pool(x)
        
        outputs = [branch1x1, branch3x3, branch5x5, branch_pool]
        return torch.cat(outputs, 1)

class Model(nn.Module):
    def __init__(self, num_classes=1000):
        """
        :param num_classes: Number of output classes
        """
        super(Model, self).__init__()
        
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3)
        self.maxpool1 = nn.MaxPool2d(3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(64, 64, kernel_size=1)
        self.conv3 = nn.Conv2d(64, 192, kernel_size=3, padding=1)
        self.maxpool2 = nn.MaxPool2d(3, stride=2, padding=1)
        
        self.inception3a = InceptionModule(192, 64, 96, 128, 16, 32, 32)
        self.inception3b = InceptionModule(256, 128, 128, 192, 32, 96, 64)
        self.maxpool3 = nn.MaxPool2d(3, stride=2, padding=1)
        
        self.inception4a = InceptionModule(480, 192, 96, 208, 16, 48, 64)
        self.inception4b = InceptionModule(512, 160, 112, 224, 24, 64, 64)
        self.inception4c = InceptionModule(512, 128, 128, 256, 24, 64, 64)
        self.inception4d = InceptionModule(512, 112, 144, 288, 32, 64, 64)
        self.inception4e = InceptionModule(528, 256, 160, 320, 32, 128, 128)
        self.maxpool4 = nn.MaxPool2d(3, stride=2, padding=1)
        
        self.inception5a = InceptionModule(832, 256, 160, 320, 32, 128, 128)
        self.inception5b = InceptionModule(832, 384, 192, 384, 48, 128, 128)
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(0.0)
        self.fc = nn.Linear(1024, num_classes)
    
    def forward(self, x):
        """
        :param x: Input tensor, shape (batch_size, 3, height, width)
        :return: Output tensor, shape (batch_size, num_classes)
        """
        x = self.maxpool1(F.relu(self.conv1(x)))
        x = F.relu(self.conv2(x))
        x = self.maxpool2(F.relu(self.conv3(x)))
        
        x = self.inception3a(x)
        x = self.inception3b(x)
        x = self.maxpool3(x)
        
        x = self.inception4a(x)
        x = self.inception4b(x)
        x = self.inception4c(x)
        x = self.inception4d(x)
        x = self.inception4e(x)
        x = self.maxpool4(x)
        
        x = self.inception5a(x)
        x = self.inception5b(x)
        
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = self.fc(x)
        
        return x

# Test code
batch_size = 10
input_channels = 3
height = 224
width = 224
num_classes = 1000

def get_inputs():
    return [torch.rand(batch_size, input_channels, height, width)]

def get_init_inputs():
    return [num_classes]
```
