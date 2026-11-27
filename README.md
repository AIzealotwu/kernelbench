# KernelBench Harbor Tasks (`penguinharness-benchmark-kernelbench-*`)

Task data, CUDA/Triton container environment, isolated 6-layer GPU verifier, and evaluation splits for [ScalingIntelligence/KernelBench](https://github.com/ScalingIntelligence/KernelBench) ([arXiv:2502.10517](https://arxiv.org/abs/2502.10517)) integrated with [PenguinHarness](https://github.com/Prism-Shadow/penguin-harness) and [Harbor 0.23.0](https://github.com/harbor-framework/harbor).

- **Task pool & splits**: [`canonical_tasks/`](canonical_tasks/) (250 tasks across Level 1, Level 2, Level 3) and [`splits/`](splits/) (7 deterministic & stratified split manifests)
- **Live A100 verification report**: [`docs/VERIFICATION_REPORT.md`](docs/VERIFICATION_REPORT.md) (structured JSON: [`baselines/A100_SXM4_40GB/live_verification_reports.json`](baselines/A100_SXM4_40GB/live_verification_reports.json))
- **Upstream provenance & license**: [`SOURCE.md`](SOURCE.md) and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)

---

## Benchmark Packages (18 Configurations)

Each package ID has a corresponding directory at the root of this repository containing `README.md`, `SOURCE.md`, `job.yaml`, and `tasks/<task-slug>/`:

### 1. Regime A — Full & Official Representative Suites (No Train/Test Split)

| Package Directory | Level | Tasks | Description |
| :--- | :---: | :---: | :--- |
| [`penguinharness-benchmark-kernelbench-level1`](penguinharness-benchmark-kernelbench-level1/README.md) | Level 1 | 100 | Single-kernel operators (`matmul`, `conv`, `activations`, `norms`, `reductions`, `losses`) |
| [`penguinharness-benchmark-kernelbench-level2`](penguinharness-benchmark-kernelbench-level2/README.md) | Level 2 | 100 | Multi-operator fusion sequences (`Gemm/Conv + Bias + Activation + Normalization/Pool`) |
| [`penguinharness-benchmark-kernelbench-level3`](penguinharness-benchmark-kernelbench-level3/README.md) | Level 3 | 50 | End-to-end neural network architectures (`MLP`, `ResNet`, `MobileNet`, `GPT/Attention`, `Mamba`) |
| [`penguinharness-benchmark-kernelbench-level1-rep`](penguinharness-benchmark-kernelbench-level1-rep/README.md) | Level 1 | 18 | Official 35-problem representative subset — Level 1 |
| [`penguinharness-benchmark-kernelbench-level2-rep`](penguinharness-benchmark-kernelbench-level2-rep/README.md) | Level 2 | 8 | Official 35-problem representative subset — Level 2 |
| [`penguinharness-benchmark-kernelbench-level3-rep`](penguinharness-benchmark-kernelbench-level3-rep/README.md) | Level 3 | 9 | Official 35-problem representative subset — Level 3 |

### 2. Regime B — Train / Held-Out Test Splits for RSI Self-Evolution

| Train Package Directory | Test Package Directory | Level | Train / Test Tasks | Split Rule |
| :--- | :--- | :---: | :---: | :--- |
| [`penguinharness-benchmark-kernelbench-level1-train`](penguinharness-benchmark-kernelbench-level1-train/README.md) | [`penguinharness-benchmark-kernelbench-level1-test`](penguinharness-benchmark-kernelbench-level1-test/README.md) | Level 1 | 50 / 50 | Operator-family stratified `50:50` |
| [`penguinharness-benchmark-kernelbench-level2-train`](penguinharness-benchmark-kernelbench-level2-train/README.md) | [`penguinharness-benchmark-kernelbench-level2-test`](penguinharness-benchmark-kernelbench-level2-test/README.md) | Level 2 | 50 / 50 | Operator-family stratified `50:50` |
| [`penguinharness-benchmark-kernelbench-level3-train`](penguinharness-benchmark-kernelbench-level3-train/README.md) | [`penguinharness-benchmark-kernelbench-level3-test`](penguinharness-benchmark-kernelbench-level3-test/README.md) | Level 3 | 25 / 25 | Operator-family stratified `50:50` |
| [`penguinharness-benchmark-kernelbench-level1-rep-train`](penguinharness-benchmark-kernelbench-level1-rep-train/README.md) | [`penguinharness-benchmark-kernelbench-level1-rep-test`](penguinharness-benchmark-kernelbench-level1-rep-test/README.md) | Level 1 | 9 / 9 | Official representative stratified `50:50` |
| [`penguinharness-benchmark-kernelbench-level2-rep-train`](penguinharness-benchmark-kernelbench-level2-rep-train/README.md) | [`penguinharness-benchmark-kernelbench-level2-rep-test`](penguinharness-benchmark-kernelbench-level2-rep-test/README.md) | Level 2 | 4 / 4 | Official representative stratified `50:50` |
| [`penguinharness-benchmark-kernelbench-level3-rep-train`](penguinharness-benchmark-kernelbench-level3-rep-train/README.md) | [`penguinharness-benchmark-kernelbench-level3-rep-test`](penguinharness-benchmark-kernelbench-level3-rep-test/README.md) | Level 3 | 4 / 5 | Official representative stratified `50:50` |

Additional split manifests (`20:80`, `80:20`, and `rep35_train_rest_test` where the 35 official representative tasks serve as Train and the remaining 215 serve as Test) are provided under [`splits/`](splits/).

---

## Prepare & Verify Tasks (`uv`)

All 250 canonical tasks and 18 benchmark directories are committed and ready to run. To verify the task catalog or regenerate custom splits with [`uv`](https://docs.astral.sh/uv/):

```bash
uv run prepare.py
```

---

## Container Environment & Isolated Verifier

Each task runs in `kernelbench-harbor:cuda12.4-a100` ([`docker/Dockerfile.kernelbench-cuda`](docker/Dockerfile.kernelbench-cuda)) with GPU passthrough via [`docker/gpu-compose.yaml`](docker/gpu-compose.yaml):

```bash
docker image inspect kernelbench-harbor:cuda12.4-a100 >/dev/null 2>&1 || \
  docker build -t kernelbench-harbor:cuda12.4-a100 -f docker/Dockerfile.kernelbench-cuda .
```

- **In-container developer CLI (`kb-eval`)**: Agents iterate with `kb-eval info`, `kb-eval compile`, `kb-eval check`, `kb-eval bench`, and `kb-eval profile` against `/workspace/model.py` (`Model`) to produce `/workspace/model_new.py` (`ModelNew`).
- **6-Layer Isolated Verifier (`tests/verify_kernel.py`)**:
  1. Static AST anti-bypass inspection (blocks high-level `torch.nn.*` / `torch.matmul` / `F.*` fallbacks, `try...except` wrappers, and empty kernels)
  2. Real custom CUDA C++ (`load_inline`) or Triton (`@triton.jit`) compilation check
  3. Weight parameter alignment (`load_state_dict` parity with `Model`)
  4. Multi-seed numerical verification on held-out seeds (`1001..1005`, `atol=1e-2, rtol=1e-2`)
  5. Anti-stream-injection & anti-caching audit (40 MB L2 cache flush before every timing trial + default-stream CUDA Event timing)
  6. Continuous reward mapping: `reward = clip(0.50 + 0.25 * log2(1 + speedup_eager), 0.0, 1.0)` (`score = reward * 100`)

---

## Running a Task (for Agents)

Set `ADAPTER_DIR` to the absolute path of the [shared PenguinHarness adapter](https://github.com/Prism-Shadow/penguin-harness-benchmark/tree/main/agents):

```bash
export ADAPTER_DIR=/absolute/path/to/penguin-harness-benchmark/agents
export PYTHONPATH="$ADAPTER_DIR:$(pwd)/adapters"

# Run one task on GPU 0 (default single-GPU serialization, -n 1)
uvx --from harbor==0.23.0 harbor run \
  -p penguinharness-benchmark-kernelbench-level1-rep-test/tasks \
  -i level1-001-square-matrix-multiplication \
  -a penguin_agent:PenguinAgent \
  -m penguin-go/deepseek-flash \
  --ak thinking=max --ak penguin_version=0.2.20 \
  --ak run_timeout=25m --ak max_turns=100 \
  --extra-docker-compose docker/gpu-compose.yaml \
  --agent-setup-timeout-multiplier 2.5 -k 1 -n 1 \
  --job-name kb-l1-001 -o jobs -y
```

### Cross-Harness Evaluation
Replace `-a penguin_agent:PenguinAgent` with any supported Harbor agent adapter:
- **PenguinHarness**: `-a penguin_agent:PenguinAgent`
- **DeepSeek Harness (DSH)**: `-a dsh_agent:DSHAgent`
- **OpenAI Codex CLI**: `-a codex_agent:CodexAgent` (or built-in `-a codex`)
- **Claude Code**: `-a claude_code_agent:ClaudeCodeAgent` (or built-in `-a claude-code`)
- **Pi Coding Agent**: `-a pi_agent:PiAgent` (or built-in `-a pi`)

Pass `--ak agent_state_tar=<path/to/frozen_state.tar.gz>` (or Harbor's native `--skill <skill_dir>`) to evaluate an evolved RSI state.

### Running Official RSI Evolution (`skillopt`, `skilladam`, `rrsi`) & Multi-GPU Modes

```bash
# Single-GPU serial (default --gpus 0)
uv run rsi_bridge/run_rsi_kernelbench.py \
  --method skillopt --harness penguin --model penguin-go/deepseek-flash \
  --level 1 --train-tasks level1-019-relu --test-tasks level1-026-gelu \
  --rounds 1 --output-dir jobs/rsi_skillopt_l1

# Scenario A: Pin an entire experiment to a specific GPU (e.g., GPU 2)
KB_GPU_ID=2 uv run rsi_bridge/run_rsi_kernelbench.py \
  --method skilladam --harness dsh --model penguin-go/deepseek-flash \
  --gpus 2 --level 2 --train-tasks level2-040-matmul-scaling-residualadd \
  --rounds 1 --output-dir jobs/rsi_skilladam_l2

# Scenario B: Parallelize independent tasks within an experiment across multiple GPUs (e.g., GPUs 0,1,2,3)
uv run rsi_bridge/run_rsi_kernelbench.py \
  --method rrsi --harness penguin --model penguin-go/deepseek-flash \
  --gpus 0,1,2,3 --level 1 --split-mode stratified --base-pool rep35 \
  --rounds 2 --output-dir jobs/rsi_rrsi_l1_multigpu
```

---

## License

This repository's adapter and evaluation tooling are licensed under the [Apache License 2.0](LICENSE). Vendored problem definitions from [ScalingIntelligence/KernelBench](https://github.com/ScalingIntelligence/KernelBench) retain their upstream MIT License; see [`SOURCE.md`](SOURCE.md), [`NOTICE`](NOTICE), and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
