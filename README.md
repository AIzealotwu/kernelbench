# KernelBench Harbor Tasks (`penguinharness-benchmark-kernelbench-*`)

Task data, CUDA/Triton container environment, isolated 6-layer GPU verifier, and evaluation splits for [ScalingIntelligence/KernelBench](https://github.com/ScalingIntelligence/KernelBench) ([arXiv:2502.10517](https://arxiv.org/abs/2502.10517)) integrated with [PenguinHarness](https://github.com/Prism-Shadow/penguin-harness) and [Harbor 0.23.0](https://github.com/harbor-framework/harbor).

- **Task pool & splits**: [`canonical_tasks/`](canonical_tasks/) (250 tasks across Level 1, Level 2, Level 3) and [`splits/`](splits/) (10 deterministic & stratified split manifests, including nested `probe12 ⊂ core50 ⊂ core100 ⊂ full250` tiers)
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

---

## Data Split Modes & 10 Bundled Split Manifests (`splits/`)

Beyond the 18 pre-materialized Harbor directories above, all 250 tasks reside in [`canonical_tasks/`](canonical_tasks/) and can be dynamically partitioned via [`harbor_kit/split_manager.py`](harbor_kit/split_manager.py) or `--split-mode` in `rsi_bridge/run_rsi_kernelbench.py`. Ten standard manifests are bundled in [`splits/`](splits/) (with nested online tiers `probe12 ⊂ core50 ⊂ core100 ⊂ full250` and `rep35 ⊂ core50` so per-task self-evolution results compose incrementally without re-running smaller tiers):

| Split Manifest (`splits/`) | `--split-mode` | Regime | Base Pool | Level 1 (Train / Test) | Level 2 (Train / Test) | Level 3 (Train / Test) | Description & Use Case |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| [`full_no_split.json`](splits/full_no_split.json) | `full_no_split` | `no_split` | `full` (250) | 100 | 100 | 50 | Full 250-problem evaluation or in-place self-evolution (`inplace_self_evolve`) |
| [`core100_no_split.json`](splits/core100_no_split.json) | `core100_no_split` | `no_split` | `core100` (100) | 40 | 40 | 20 | Nested 100-problem medium-scale tier (`core50 ⊂ core100 ⊂ full250`, proportional `2:2:1` across all 18 operator families) |
| [`core50_no_split.json`](splits/core50_no_split.json) | `core50_no_split` | `no_split` | `core50` (50) | 20 | 20 | 10 | Nested 50-problem online core suite (`rep35 ⊂ core50`, covers all 18 operator families including L1 `scan_attention_loss` & L3 `vision_transformer`) |
| [`rep35_no_split.json`](splits/rep35_no_split.json) | `rep35_no_split` | `no_split` | `rep35` (35) | 18 | 8 | 9 | Official 35 representative problems (`ScalingIntelligence/KernelBench`) without train/test split |
| [`probe12_no_split.json`](splits/probe12_no_split.json) | `probe12_no_split` | `no_split` | `probe12` (12) | 4 | 4 | 4 | Nested 12-problem fast online ablation probe (`probe12 ⊂ core50`, 12 distinct families) |
| [`rep35_train_rest_test.json`](splits/rep35_train_rest_test.json) | **`rep35_train_rest_test`** | `train_test` | `full` (250) | **18 / 82** | **8 / 92** | **9 / 41** | **Official 35 representative problems as Train, remaining 215 problems as held-out Test** — ideal for evolving on the compact official subset and testing broad out-of-distribution generalization |
| [`stratified_full_det.json`](splits/stratified_full_det.json) | `stratified` (`--train-ratio 0.5`) | `train_test` | `full` (250) | 50 / 50 | 50 / 50 | 25 / 25 | Operator-family stratified `50:50` deterministic split across all 250 problems |
| [`stratified_full_20_80_det.json`](splits/stratified_full_20_80_det.json) | `stratified` (`--train-ratio 0.2`) | `train_test` | `full` (250) | 20 / 80 | 20 / 80 | 10 / 40 | Operator-family stratified `20:80` deterministic split (low-resource training, large held-out test) |
| [`stratified_full_80_20_det.json`](splits/stratified_full_80_20_det.json) | `stratified` (`--train-ratio 0.8`) | `train_test` | `full` (250) | 80 / 20 | 80 / 20 | 40 / 10 | Operator-family stratified `80:20` deterministic split (large training pool, compact held-out test) |
| [`stratified_rep35_det.json`](splits/stratified_rep35_det.json) | `stratified` (`--base-pool rep35 --train-ratio 0.5`) | `train_test` | `rep35` (35) | 9 / 9 | 4 / 4 | 4 / 5 | Operator-family stratified `50:50` split within the 35 official representative problems |

In addition to `deterministic` (Bresenham even-spacing within each operator family), `--split-mode stratified` supports `--sampling seeded --seed <INT>` for reproducible multi-seed random splits within each operator family, and `--split-mode custom_json --custom-split <path.json>` for user-defined partitions.

---

## Prepare & Verify Tasks (`uv`)

All 250 canonical tasks and 18 benchmark directories are committed and ready to run. To verify the task catalog or re-materialize benchmark directories for any split mode (`rep35_train_rest_test`, `20:80`, `80:20`, or custom splits) directly from `canonical_tasks/` with [`uv`](https://docs.astral.sh/uv/):

```bash
# Verify all 250 canonical tasks, 18 benchmark directories, and 10 split manifests
uv run prepare.py

# Export RFC-0001 packages/ for Prism-Shadow/penguin-harness-benchmark
uv run prepare.py --output-packages-dir ../penguin-harness-benchmark/packages

# Re-materialize level{1,2,3}-{train,test} using Official 35 Representative as Train and remaining 215 as Test
uv run prepare.py --split-mode rep35_train_rest_test

# Re-materialize level{1,2,3}-{train,test} with 20:80 operator-family stratified split
uv run prepare.py --split-mode stratified --base-pool full --train-ratio 0.2

# Restore default 18 benchmark directories (50:50 stratified + full/rep35 no-split)
uv run prepare.py --split-mode all_standard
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
  --ak run_timeout=15m --ak max_turns=100 \
  --extra-docker-compose docker/gpu-compose.yaml \
  --agent-setup-timeout-multiplier 2.5 -k 1 -n 1 \
  --job-name kb-l1-001 -o jobs -y

# Or run a whole benchmark package via its job.yaml (already includes docker/gpu-compose.yaml)
uvx --from harbor==0.23.0 harbor run \
  -c penguinharness-benchmark-kernelbench-level1-rep/job.yaml \
  --job-name kernelbench-level1-rep-attempt-1 -y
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

`rsi_bridge/run_rsi_kernelbench.py` supports explicit tasks, split modes (`--split-mode`), direct Prism-Shadow benchmark IDs (`--train-benchmark` / `--test-benchmark`), multi-attempt evaluation (`--test-attempts 3`), and exports both `experiment_report.json` and RFC-0002 bundles (`meta_info.yaml`, `train-<n>/`, `test/` under `<output-dir>/rfc0002/`):

```bash
# Single-GPU serial (default --gpus 0) on explicit tasks
uv run rsi_bridge/run_rsi_kernelbench.py \
  --method skillopt --harness penguin --model penguin-go/deepseek-flash \
  --level 1 --train-tasks level1-019-relu --test-tasks level1-026-gelu \
  --rounds 1 --output-dir jobs/rsi_skillopt_l1

# Direct Prism-Shadow benchmark IDs with 3-attempt held-out evaluation (RFC-0002)
uv run rsi_bridge/run_rsi_kernelbench.py \
  --method skillopt --harness penguin --model penguin-go/deepseek-flash \
  --train-benchmark penguinharness-benchmark-kernelbench-level1-rep-train \
  --test-benchmark penguinharness-benchmark-kernelbench-level1-rep-test \
  --rounds 2 --test-attempts 3 --output-dir jobs/rsi_skillopt_l1_rep_rfc0002

# Official 35 Representative as Train -> Remaining 215 as Held-Out Test (rep35_train_rest_test)
# Level 1: 18 train / 82 test | Level 2: 8 train / 92 test | Level 3: 9 train / 41 test
uv run rsi_bridge/run_rsi_kernelbench.py \
  --method skillopt --harness penguin --model penguin-go/deepseek-flash \
  --level 1 --split-mode rep35_train_rest_test \
  --rounds 2 --output-dir jobs/rsi_skillopt_l1_rep35_train_rest_test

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

#### Per-Task Isolated Online Self-Evolution (`probe12` / `rep35` / `core50` / `core100` / `full250`)
Passing `--split-mode core50_no_split` to a single `run_rsi_kernelbench.py` command evolves **one shared `SKILL.md` across all tasks in that level**. When each problem must evolve **independently on itself** (zero cross-task state sharing), invoke `run_rsi_kernelbench.py` once per `task_slug` with `--regime inplace_self_evolve` and a dedicated `--output-dir`:

```bash
# Single problem evolving strictly on itself (Level 1 example)
uv run rsi_bridge/run_rsi_kernelbench.py \
  --method skillopt --harness penguin --model penguin-go/deepseek-flash \
  --regime inplace_self_evolve --level 1 --train-tasks level1-023-softmax \
  --rounds 3 --output-dir jobs/online_isolated/level1-023-softmax

# Batch loop over a nested online tier (e.g., splits/core50_no_split.json, Level 2)
# Because probe12 ⊂ core50 ⊂ core100 ⊂ full250 (and rep35 ⊂ core50), finished per-task
# directories from smaller tiers can be reused directly when scaling up.
for slug in $(python3 -c "import json; d=json.load(open('splits/core50_no_split.json')); print(' '.join(x['task_slug'] for x in d['benchmarks']['level2-core50']))"); do
  uv run rsi_bridge/run_rsi_kernelbench.py \
    --method skillopt --harness penguin --model penguin-go/deepseek-flash \
    --regime inplace_self_evolve --level 2 --train-tasks "$slug" \
    --rounds 3 --output-dir "jobs/online_core50/$slug"
done
```

---

## Live A100 Verification Across All 5 Harnesses (`penguin`, `dsh`, `codex`, `claude-code`, `pi`)

All 5 target agent harnesses and all 3 official RSI algorithms (`skillopt`, `skilladam`, `rrsi`) have been verified end-to-end on `1 × NVIDIA A100-SXM4-40GB` (`sm_80`, Driver `550.163.01`, CUDA `12.4`, `penguin-go/deepseek-flash`). See [`docs/VERIFICATION_REPORT.md`](docs/VERIFICATION_REPORT.md) and [`baselines/A100_SXM4_40GB/live_verification_reports.json`](baselines/A100_SXM4_40GB/live_verification_reports.json) for full telemetry:

| Exp | RSI Method | Target Harness | Level & Task(s) | Regime | Train Score (`v0` $\rightarrow$ `v1`) | Speedup vs PyTorch Eager | Final / Held-Out Outcome |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **1** | `skillopt` | `dsh` (`dsh_agent:DSHAgent`) | L1 `level1-019-relu` $\rightarrow$ `level1-026-gelu` | `split_train_test` | `75.39` $\rightarrow$ **`100.00`** | `1.0215x` $\rightarrow$ `191.16x` | Held-Out Test `75.35` $\rightarrow$ **`75.39`** (`+0.04`, `v1` Accepted) |
| **2** | `skilladam` | `dsh` (`dsh_agent:DSHAgent`) | L2 `level2-040-matmul-scaling-residualadd` | `split_train_test` | `0.00` $\rightarrow$ **`77.15`** (`+77.15`) | `0.00x` $\rightarrow$ **`1.1227x`** (`30.2 ms` $\rightarrow$ `26.9 ms`) | Train `v1` Accepted (`77.15`); Held-Out Test `100.00` $\rightarrow$ `0.00` (`level2-018` `nvcc` error) |
| **3** | `rrsi` | `penguin` (`PenguinAgent` `0.2.20`) | L3 `level3-001-mlp` | `inplace_self_evolve` | `83.06` (`H_0`) vs `81.69` (`v1`) | **`1.5007x`** (`10.70 ms` $\rightarrow$ `7.13 ms`) | **`83.06`** (`v1` Rejected by Alg. 2 Floor; `H_0` Retained) |
| **4** | `skillopt` | `codex` (`CodexAgent` `0.172.0`) | L1 `level1-023-softmax` | `inplace_self_evolve` | `88.90` (`v0`) vs `88.65` (`v1`) | **`1.9401x`** (`18.80 ms` $\rightarrow$ `9.69 ms`) | **`88.90`** (`v1` Rejected; `v0` Retained) |
| **5** | `skilladam` | `claude-code` (`ClaudeCodeAgent` `2.1.332`) | L1 `level1-026-gelu` | `inplace_self_evolve` | `0.00` $\rightarrow$ **`75.25`** (`+75.25`) | `0.00x` $\rightarrow$ **`1.0139x`** (`9.50 ms` $\rightarrow$ `9.37 ms`) | **`75.25`** (`v1` Accepted; `EIT.json` fixed missing candidate & `m.def`) |
| **6** | `rrsi` | `pi` (`PiAgent` `0.74.2`) | L1 `level1-040-layernorm` | `inplace_self_evolve` | `100.00` (`H_0`) vs `100.00` (`v1`) | **`16.3462x`** (`10.20 ms` $\rightarrow$ `0.624 ms`) | **`100.00`** (`v1` Cost-Rejected by Alg. 2 $\Delta C = +2.76$; `H_0` Retained) |
| **7** | `skillopt` | `penguin` (`PenguinAgent` `0.2.20`) | L1 `level1-021-sigmoid`, `level1-022-tanh` $\rightarrow$ `level1-025-swish` (`r=2`) | `split_train_test` | `74.81` (`v0`) $\rightarrow$ **`75.40`** (`v1`, Accepted) $\rightarrow$ `75.36`/`75.03` (`v2`/`v2_slow`) | `0.9896x` $\rightarrow$ **`1.0220x`** (`v1`) | Train `v1` Frozen (`+0.59`); Held-Out Test `94.64` $\rightarrow$ `0.00` (`pass` static check) |
| **8** | `skilladam` | `codex` (`CodexAgent` `0.172.0`) | L2 `level2-001`, `level2-004` $\rightarrow$ `level2-009` (`r=2`, `12m`) | `split_train_test` | `33.68` (`no-skill`) $\rightarrow$ `61.52` (`v0`) $\rightarrow$ **`62.89`** (`v1`, Accepted) $\rightarrow$ `29.05` (`v2`) | Test `0.8603x` $\rightarrow$ **`7.4054x`** | Held-Out Test `72.39` $\rightarrow$ **`100.00`** (**`+27.61`**, `v1` Frozen, `kernel_peak_vram=553MB`) |
| **9** | `rrsi` | `dsh` (`dsh_agent:DSHAgent`) | L1 `level1-019`, `level1-026` $\rightarrow$ `level1-020` (`r=2`, `calib=2`) | `split_train_test` | **`83.17`** (`H_0`) vs `75.27` (`v1`) / `75.39` (`v2`, Cost-Rejected) | **`1.4687x`** (`H_0`) | Held-Out Test `75.25` $\rightarrow$ **`75.27`** (`+0.02`, `H_0` Retained; `dsh` cache 95%+) |
| **10** | `skillopt` | `pi` (`PiAgent` `0.74.2`) | L2 `level2-rep-train` (`level2-002`) | `inplace_self_evolve` | `0.00` (`v0`) $\rightarrow$ **`94.47`** (`v1`, Accepted) | `0.00x` $\rightarrow$ **`2.4312x`** | **`94.47`** (`+94.47`, `v1` Accepted; `--train-benchmark` & RFC-0002 verified) |
| **11** | `@penguinharness/skillopt-rsi-toolkit` (`0.2.19-rc.1`, native plugin) | `penguin` (`PenguinAgent` `0.2.20`) | L1 `level1-rep-train` (`level1-026-gelu`) $\rightarrow$ `level1-rep-test` (`level1-040-layernorm`) | `split_train_test` | `0.00` (`v0`) / `0.00` (`v1`) $\rightarrow$ **`74.55`** (`v2`, Accepted) | Test `16.26x` (`baseline`) / `10.10x` (`final`) | Held-Out Test `100.00` $\rightarrow$ **`100.00`** (`scoreboard.yaml` written; exposed `time_budget_note` & early-candidate discipline) |

---

## License

This repository's adapter and evaluation tooling are licensed under the [Apache License 2.0](LICENSE). Vendored problem definitions from [ScalingIntelligence/KernelBench](https://github.com/ScalingIntelligence/KernelBench) retain their upstream MIT License; see [`SOURCE.md`](SOURCE.md), [`NOTICE`](NOTICE), and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
