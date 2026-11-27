# Source Provenance

- **Upstream Repository**: https://github.com/ScalingIntelligence/KernelBench
- **Paper**: *KernelBench: Can LLMs Write Efficient GPU Kernels?* (Ouyang et al., arXiv:2502.10517)
- **Upstream Commit**: `a3dd6fb8325f848dc3ed66efeb4adcebe13fc8c1`
- **Upstream License**: MIT License
- **Harbor Conversion**: All 250 problems across Level 1 (100), Level 2 (100), and Level 3 (50) converted to Harbor `schema_version = "1.3"` GPU tasks with isolated 6-layer verification (`tests/verify_kernel.py`) and in-container profiling (`kb-eval`).
