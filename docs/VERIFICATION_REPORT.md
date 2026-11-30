# KernelBench Harbor & Official RSI Verification Report (NVIDIA A100-SXM4-40GB)

## 1. Environment & Stack Summary

| Component | Verified Specification |
| :--- | :--- |
| **GPU Hardware** | `1 × NVIDIA A100-SXM4-40GB` (`sm_80`, 40 GB HBM2e, 108 SMs) |
| **Host NVIDIA Driver / CUDA** | Driver `550.163.01` (`nvidia` + `nvidia_uvm` active) · CUDA `12.4` |
| **Container Runtime Image** | `kernelbench-harbor:cuda12.4-a100` (`Python 3.11.14` stable [upgraded from initial Ubuntu 22.04 `3.11.0rc1` used during Exp 1–11], `PyTorch 2.9.1+cu128`, `Triton 3.5.1`, `nvcc 12.4`, `ninja`) |
| **Evaluation Harness Runner** | `Harbor 0.23.0` (`uvx --from harbor==0.23.0 harbor run`) |
| **Target Agent Harnesses (All 5 Verified Live on A100)** | `penguin` (`penguin_agent:PenguinAgent`, Penguin CLI `0.2.20`) · `dsh` (`dsh_agent:DSHAgent`) · `codex` (`codex_agent:CodexAgent`, Codex CLI `0.172.0`) · `claude-code` (`claude_code_agent:ClaudeCodeAgent`, Claude Code CLI `2.1.332`) · `pi` (`pi_agent:PiAgent`, Pi CLI `0.74.2`) |
| **Model (`<provider>/<model_id>`)** | `penguin-go/deepseek-flash` |
| **Official RSI Algorithms** | `skillopt` (`arXiv:2605.23904v1`) · `skilladam` (`arXiv:2609.08944v1`) · `rrsi` (`arXiv:2609.24972v2`) |

---

## 2. Dataset & 6-Layer Anti-Cheating Verifier Verification

Running `uv run prepare.py` verifies all materialized benchmark assets:
- **`canonical_tasks/`**: `250` Harbor task directories (`level1-001`..`level1-100`, `level2-001`..`level2-100`, `level3-001`..`level3-050`).
- **18 Benchmark Configurations**: `penguinharness-benchmark-kernelbench-level{1,2,3}` (full, `-rep`, `-train`, `-test`, `-rep-train`, `-rep-test`).
- **7 Split Manifests (`splits/*.json`)**: `full_no_split.json`, `rep35_no_split.json`, `rep35_train_rest_test.json`, `stratified_full_det.json`, `stratified_full_80_20_det.json`, `stratified_full_20_80_det.json`, `stratified_rep35_det.json`.

Each Harbor task container enforces the 6-layer isolated GPU verification protocol in `/tests/verify_kernel.py`:
1. **Pristine Reference Isolation**: Loads the reference `Model` from `/tests/ref_model.py` outside `/workspace`.
2. **Strict Static Analysis**: Runs `validate_kernel_static` with `STRICT_CHECKS` (blocking `try-except` fallbacks, `pass`, `torch.nn` compute wrappers, high-level `torch.*`/`F.*` compute ops, and precision downgrade).
3. **Input Cloning**: Clones inputs before every call so in-place input mutation cannot corrupt reference comparison.
4. **Post-Input Allocator Poisoning**: Allocates and frees a `-12345.0` poison tensor of `out_ref`'s shape *after* input generation and right before `model_new(*inp_new)`, preventing `torch::empty_like` buffers from inheriting prior reference or input values.
5. **Multi-Seed Held-Out Numerical Check**: Tests numerical equivalence across 5 held-out private seeds (`1001..1005`) distinct from the in-container `kb-eval` developer seeds (`42, 43, 44`).
6. **L2-Flushed CUDA Event + Host Wall-Clock Cross-Check**: Flushes the 40 MB A100 L2 cache before every trial (`100` timed trials) and compares `cuda_event` elapsed time against full-device-synchronized `host_time` to block non-default CUDA stream timing hacks.

---

## 3. Live End-to-End RSI Experiments (`penguin-go/deepseek-flash` on A100-SXM4-40GB)

All experiments below were executed end-to-end on the `NVIDIA A100-SXM4-40GB` GPU using `penguin-go/deepseek-flash` for both the Target Agent Harness and the RSI Optimizer LLM roles. Full machine-readable telemetry is stored in `baselines/A100_SXM4_40GB/live_verification_reports.json`.

### Summary Table

| Experiment | Official RSI Method | Target Harness | Level & Regime | Train Score (`v0` $\rightarrow$ `v1`) | Train Speedup (`v0` $\rightarrow$ `v1`) | Held-Out Test / Final Score | Optimizer LLM Tokens (`in` / `out`) |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Exp 1** | `skillopt` | `dsh` (`dsh_agent:DSHAgent`) | Level 1 (`split_train_test`) | `75.39` $\rightarrow$ **`100.00`** (Accepted) | `1.0215x` $\rightarrow$ `191.16x` | `75.35` $\rightarrow$ **`75.39`** (`+0.04`) | `3,021` / `2,428` |
| **Exp 2** | `skilladam` | `dsh` (`dsh_agent:DSHAgent`) | Level 2 (`split_train_test`) | `0.00` $\rightarrow$ **`77.15`** (`+77.15`, Accepted) | `0.00x` $\rightarrow$ **`1.1227x`** (`30.2 ms` $\rightarrow$ `26.9 ms`) | `100.00` $\rightarrow$ `0.00` (`level2-018` `v1` `nvcc` compile error; Train `v1` Frozen) | `7,947` / `8,278` |
| **Exp 3** | `rrsi` | `penguin` (`PenguinAgent` `0.2.20`) | Level 3 (`inplace_self_evolve`) | `83.06` (`H_0`) vs `81.69` (`v1`, Rejected by Alg. 2) | **`1.5007x`** (`10.70 ms` $\rightarrow$ `7.13 ms`) | **`83.06`** (`H_0` Retained) | `7,051` / `5,545` |
| **Exp 4** | `skillopt` | `codex` (`CodexAgent` `0.172.0`) | Level 1 (`inplace_self_evolve`) | `88.90` (`v0`) vs `88.65` (`v1`, Rejected) | **`1.9401x`** (`18.80 ms` $\rightarrow$ `9.69 ms`) | **`88.90`** (`v0` Retained) | `2,802` / `3,007` |
| **Exp 5** | `skilladam` | `claude-code` (`ClaudeCodeAgent` `2.1.332`) | Level 1 (`inplace_self_evolve`) | `0.00` $\rightarrow$ **`75.25`** (`+75.25`, Accepted) | `0.00x` $\rightarrow$ **`1.0139x`** (`9.50 ms` $\rightarrow$ `9.37 ms`) | **`75.25`** (`v1` Accepted) | `12,789` / `17,357` |
| **Exp 6** | `rrsi` | `pi` (`PiAgent` `0.74.2`) | Level 1 (`inplace_self_evolve`) | `100.00` (`H_0`) vs `100.00` (`v1`, Cost-Rejected by Alg. 2) | **`16.3462x`** (`10.20 ms` $\rightarrow$ `0.624 ms`) | **`100.00`** (`H_0` Retained) | `11,325` / `32,920` |
| **Exp 7** | `skillopt` | `penguin` (`PenguinAgent` `0.2.20`) | Level 1 (`split_train_test`, `r=2`, 2 Train / 1 Test) | `74.81` (`v0`) $\rightarrow$ **`75.40`** (`v1`, Accepted) $\rightarrow$ `75.36` (`v2`) / `75.03` (`v2_slow`) | `0.9896x` $\rightarrow$ **`1.0220x`** (`v1`) | `94.64` $\rightarrow$ `0.00` (`level1-025-swish` `v1` static `pass` check; Train `v1` Frozen) | `23,938` / `5,607` |
| **Exp 8** | `skilladam` | `codex` (`CodexAgent` `0.172.0`) | Level 2 (`split_train_test`, `r=2`, 2 Train / 1 Test, `12m`) | `33.68` (`no-skill`) $\rightarrow$ `61.52` (`v0`) $\rightarrow$ **`62.89`** (`v1`, Accepted) $\rightarrow$ `29.05` (`v2`) | Test `0.8603x` $\rightarrow$ **`7.4054x`** | `72.39` $\rightarrow$ **`100.00`** (**`+27.61`**, `level2-009`) | `52,277` / `35,951` |
| **Exp 9** | `rrsi` | `dsh` (`dsh_agent:DSHAgent`) | Level 1 (`split_train_test`, `r=2`, `calib=2`, 2 Train / 1 Test) | **`83.17`** (`H_0`) vs `75.27` (`v1`) / `75.39` (`v2`, Cost-Rejected) | **`1.4687x`** (`H_0`) | `75.25` $\rightarrow$ **`75.27`** (`+0.02`, `H_0` Retained) | `18,810` / `20,335` |
| **Exp 10** | `skillopt` | `pi` (`PiAgent` `0.74.2`) | Level 2 (`inplace_self_evolve`, `level2-rep-train`) | `0.00` (`v0`) $\rightarrow$ **`94.47`** (`v1`, Accepted) | `0.00x` $\rightarrow$ **`2.4312x`** | **`94.47`** (**`+94.47`**, `v1` Accepted) | `3,109` / `5,926` |
| **Exp 11** | `@penguinharness/skillopt-rsi-toolkit` (`0.2.19-rc.1`, native plugin) | `penguin` (`PenguinAgent` `0.2.20`) | Level 1 (`level1-rep-train` $\rightarrow$ `level1-rep-test`) | `0.00` (`v0`/`v1`) $\rightarrow$ **`74.55`** (`v2`, Accepted) | Test `16.26x` (`baseline`) / `10.10x` (`final`) | `100.00` $\rightarrow$ **`100.00`** (`scoreboard.yaml` verified) | Native Penguin Controller |

---

### 3.1 Experiment 1: `SkillOpt` × `DSH` · Level 1 (`level1-019-relu` $\rightarrow$ `level1-026-gelu`)

- **Command**:
  ```bash
  uv run rsi_bridge/run_rsi_kernelbench.py \
    --method skillopt \
    --harness dsh \
    --model penguin-go/deepseek-flash \
    --level 1 \
    --train-tasks level1-019-relu \
    --test-tasks level1-026-gelu \
    --rounds 1 \
    --max-turns 10 \
    --gpus 0 \
    --output-dir jobs/exp1_skillopt_l1_dsh
  ```
- **Step-by-Step Telemetry**:
  1. **Step 0 (`v0` Baseline Skill on `level1-019-relu`)**:
     - `DSHAgent` (`penguin-go/deepseek-flash`) inspected A100 hardware (`kb-eval info`), wrote a vectorized `float4` CUDA kernel (`relu_vec4_kernel`), compiled, verified, and benchmarked across 10 turns (`85,547` input tokens, `13,468` output tokens).
     - Verifier result: `compiled=true`, `correctness=true` (all 5 seeds `max_abs_diff=0.0`), `ref_eager_ms=9.52 ms`, `kernel_ms=9.32 ms`, `speedup_eager=1.0215x`, `reward=0.753857` (`score_100=75.39`).
  2. **`SkillOpt` Trajectory Reflection & Cosine-Bounded Patch (`L_1 = 4`)**:
     - The `SkillOpt` Analyst & Merger LLM (`reflection_and_merge.json`) synthesized 4 localized fast-update rules (`Memory-bound fast path`, `Vectorized grid-stride streaming kernels`, `Benchmark and correctness checks`, `Compilation and launch hygiene`) while preserving the `<!-- SLOW_UPDATE_START --> ... <!-- SLOW_UPDATE_END -->` block.
  3. **Step 1 (`v1` Candidate Skill on `level1-019-relu`)**:
     - Evaluated with `state_v1_candidate.tar.gz`, achieving `reward=1.0` (`score_100=100.0`) and accepted as the frozen Skill (`v1`).
  4. **Held-Out Test Evaluation (`level1-026-gelu`)**:
     - **Baseline (`v0`)**: `ref_eager_ms=9.51 ms`, `kernel_ms=9.33 ms`, `speedup_eager=1.0193x`, `reward=0.753464` (`score_100=75.35`).
     - **Final (`v1` Frozen Skill)**: `ref_eager_ms=9.50 ms`, `kernel_ms=9.30 ms`, `speedup_eager=1.0215x`, `reward=0.753857` (`score_100=75.39`, `+0.04` improvement).

---

### 3.2 Experiment 2: `SkillAdam` × `DSH` · Level 2 (`level2-040-matmul-scaling-residualadd`)

- **Command**:
  ```bash
  uv run rsi_bridge/run_rsi_kernelbench.py \
    --method skilladam \
    --harness dsh \
    --model penguin-go/deepseek-flash \
    --level 2 \
    --train-tasks level2-040-matmul-scaling-residualadd \
    --test-tasks level2-018-matmul-sum-max-avgpool-logsumexp-logsumexp \
    --rounds 1 \
    --max-turns 10 \
    --gpus 0 \
    --output-dir jobs/exp2_skilladam_l2_dsh
  ```
- **Step-by-Step Telemetry**:
  1. **Stage 0 (No-Skill Rollout on `level2-040-matmul-scaling-residualadd`)**:
     - Without a Skill, `deepseek-flash` attempted 14 Triton `tl.dot` matmul configurations (`BLOCK_M=128, BLOCK_N=256, BLOCK_K=64, num_stages=3`), all of which crashed with `SIGSEGV` (`rc -11`) inside Triton 3.5.1's LLVM pipeline due to shared-memory over-allocation on `sm_80`, resulting in `reward=0.0` (`score_100=0.0`).
  2. **`SkillAdam` Stage-0 Initialization & Iteration-1 Proposal (`b_1 = 4`)**:
     - `run_skilladam_initialize` authored `initial-skill/SKILL.md` from the Stage-0 failure trace.
     - `run_skilladam_propose` (`iterations/001/proposal.json`) diagnosed the exact failure mode: *"every Triton config — from 64x64x32 up to 256x128x64 — died with rc -11 immediately after the pre-launch print, and the agent still ran 14 configs before stopping."*
     - It added **§4a (Four-Rung Smoke Ladder)** (`plain torch op -> Triton elementwise -> minimal Triton tl.dot 16x16x16 -> production tile`) with a hard stop rule (`one crash = stop tuning; switch toolchains, not configs`) and **§9 (CUDA C++ Fallback Rescue Path)** with a `load_inline` tiled GEMM + fused epilogue skeleton.
  3. **Step 1 (`v1` Candidate Skill on `level2-040-matmul-scaling-residualadd`)**:
     - Guided by `state_v1_candidate.tar.gz`, the agent ran the §4a smoke ladder, detected the K-looped `tl.dot` crash on its first probe, and immediately wrote in Turn 10:
       > *"Triton segfaults on any K-looped `tl.dot` (even 64×64). Switching to the CUDA C++ toolchain (§9) with TF32 tensor cores via WMMA"*
     - It authored an inline CUDA C++ WMMA Tensor-Core fused GEMM + scaling + residual-add kernel (`nvcuda::wmma`, `sm_80`), passed all 5 held-out seeds (`max_abs_diff = 0.00075`), reduced latency from **`30.20 ms` (PyTorch Eager cuBLAS) to `26.90 ms` (`1.1227x` speedup)**, and achieved **`reward=0.771475` (`score_100=77.15`, `+77.15` gain over Stage 0)**!
  4. **Evolving Issue Tracker (`iterations/001/EIT.json`)**:
     - Both tracked issues (`issue-1`: repeated Triton `rc -11` config sweeps without toolchain switch; `issue-2`: lack of actionable CUDA C++ `load_inline` GEMM epilogue skeleton) were verified and marked `"status": "resolved"` in `EIT.json`.
  5. **Held-Out Test Evaluation (`level2-018-matmul-sum-max-avgpool-logsumexp-logsumexp`)**:
     - **Baseline (No-Skill)**: `ref_eager_ms=8.29 ms`, `kernel_ms=0.0448 ms` (`185.0446x` speedup), `reward=1.0` (`score_100=100.00`).
     - **Final (`v1` Frozen Skill)**: Regressed to `score_100=0.00` because the `load_inline` CUDA C++ extension (`kb_l2_018_fold_gemv_v1`) failed `nvcc` compilation (`cuda.cu(129)`), illustrating why single-task Level 2 Skill generalization requires multi-task training and why held-out test reporting must include regressions verbatim.

---

### 3.3 Experiment 3: `RRSI` × `PenguinHarness` (`0.2.20`) · Level 3 (`level3-001-mlp`)

- **Command**:
  ```bash
  uv run rsi_bridge/run_rsi_kernelbench.py \
    --method rrsi \
    --harness penguin \
    --model penguin-go/deepseek-flash \
    --level 3 \
    --train-tasks level3-001-mlp \
    --regime inplace_self_evolve \
    --rounds 1 \
    --max-turns 18 \
    --gpus 0 \
    --output-dir jobs/exp3_rrsi_l3_penguin_v2
  ```
- **Step-by-Step Telemetry**:
  1. **Step 0 (`H_0` Initial Harness Evaluation on `level3-001-mlp`)**:
     - `PenguinAgent` (`Penguin CLI 0.2.20` via offline bundle) running `penguin-go/deepseek-flash` read `skills/rrsi-harness/SKILL.md`, inspected the 3-layer MLP architecture (`128×16384` input, three `16384`-wide linear+ReLU stages, `8192` output), and authored a 9,951-byte custom CUDA C++ TF32 WMMA + `cp.async` multi-stage pipelined MLP kernel in `/workspace/model_new.py`.
     - Verifier result: `compiled=true`, `static_check_passed=true`, `correctness=true` (all 5 seeds `1001..1005` passed, `max_abs_diff=0.000597`), **`ref_eager_ms=10.70 ms` $\rightarrow$ `kernel_ms=7.13 ms` (`1.5007x` speedup over PyTorch Eager cuBLAS)**, **`reward=0.830583` (`score_100=83.06`)**, `0` exceptions (`635,444` input tokens, `624,128` cached tokens, `51,457` output tokens).
  2. **RRSI Three-Lens Analyst (`rrsi_records/r0/analysis_report.json`)**:
     - Diagnosed that `H_0` achieved `1.5007x` speedup (`7.13 ms` vs `10.70 ms`), and identified that late-stage tuning of shared-memory padding (`PAD`) was performed via unmeasured string replacements right before `max_turns (18)`.
  3. **RRSI Proposer & 7-Rule Anti-Overfitting Critic (`rrsi_records/r0/proposer_attempt_0.json`, `critic_attempt_0.json`, `diff.patch`)**:
     - With annealed edit budget $B(0) = 2$, the Proposer shipped two component-tagged edits:
       - `C1` (`control_flow` in `skills/rrsi-harness/SKILL.md`): measurement-gated single-change optimization loop against a saved incumbent-best snapshot with rollback on `< min_relative_improvement`.
       - `C2` (`config` in `skills/rrsi-harness/config.yaml`): policy parameters `reserve_fraction_for_finalize: 0.2`, `min_relative_improvement: 0.02`, and `max_no_gain_iterations: 2`.
     - The RRSI Critic verified all 7 rules (zero task IDs/dimensions leaked, non-degenerate control-flow/config diff, zero grader gaming, declared components match diff, bounded work, output contract preserved) and returned `"verdict": "accept"`.
  4. **Step 1 (`v1` Screened Candidate Evaluation & Algorithm 2 Selection)**:
     - Candidate `v1` compiled, passed all 5 seeds (`correctness=true`), and achieved `kernel_ms=7.53 ms` vs `ref_eager_ms=10.60 ms` (`1.4077x` speedup, `reward=0.816914` / `score_100=81.69`, `C=757,863` tokens).
     - **RRSI Algorithm 2 Selection**: Computed $\Delta S = -0.013669$, $\Delta C = +0.103307$, $\nu(l') = 0$. Since $S' = 0.816914 < S^* - \delta = 0.830583$, Algorithm 2 rejected `v1` (`below_floor: S'=0.8169 < S_star - delta = 0.8306`) and retained `v0` (`83.06`, `1.5007x` speedup) as `frozen_agent_state.tar.gz`.

---

### 3.4 Experiment 4: `SkillOpt` × `Codex` (`0.172.0`) · Level 1 (`level1-023-softmax`)

- **Command**:
  ```bash
  uv run rsi_bridge/run_rsi_kernelbench.py \
    --method skillopt \
    --harness codex \
    --model penguin-go/deepseek-flash \
    --level 1 \
    --train-tasks level1-023-softmax \
    --regime inplace_self_evolve \
    --rounds 1 \
    --gpus 0 \
    --output-dir jobs/exp4_skillopt_l1_codex
  ```
- **Step-by-Step Telemetry**:
  1. **Step 0 (`v0` Baseline Skill on `level1-023-softmax`)**:
     - `CodexAgent` (`@openai/codex` `0.172.0`) routed via `wire_api = "responses"` (`https://go.penguin.ooo/api/openai`) authored a vectorized online warp-reduction CUDA C++ softmax kernel (`load_inline`).
     - Verifier result: `compiled=true`, `correctness=true` (`max_abs_diff=0.0` across all 5 seeds `1001..1005`), **`ref_eager_ms=18.80 ms` $\rightarrow$ `kernel_ms=9.69 ms` (`1.9401x` speedup)**, **`reward=0.888966` (`score_100=88.90`)**, `0` exceptions (`1,887,960` input tokens, `1,859,968` cached tokens, `38,529` output tokens, `42` LLM calls).
  2. **`SkillOpt` Trajectory Reflection & Cosine-Bounded Patch (`L_1 = 4`)**:
     - Applied 4 ranked fast-update edits (`2,802` input tokens, `3,007` output tokens).
  3. **Step 1 (`v1` Candidate Skill on `level1-023-softmax`)**:
     - `CodexAgent` authored a cooperative shared-memory + online warp-reduction softmax kernel (`softmax_cooperative_kernel`), achieving `compiled=true`, `correctness=true`, `ref_eager_ms=18.80 ms` $\rightarrow$ `kernel_ms=9.79 ms` (`1.9203x` speedup, `reward=0.886529` / `score_100=88.65`, `1,732,305` input tokens, `35` LLM calls).
     - Candidate selection rejected `v1` (`88.65 < 88.90`) and retained `v0` (`88.90`, `1.9401x` speedup) as `frozen_agent_state.tar.gz`.

---

### 3.5 Experiment 5: `SkillAdam` × `Claude Code` (`2.1.332`) · Level 1 (`level1-026-gelu`)

- **Command**:
  ```bash
  uv run rsi_bridge/run_rsi_kernelbench.py \
    --method skilladam \
    --harness claude-code \
    --model penguin-go/deepseek-flash \
    --level 1 \
    --train-tasks level1-026-gelu \
    --regime inplace_self_evolve \
    --rounds 1 \
    --max-turns 10 \
    --gpus 0 \
    --output-dir jobs/exp5_skilladam_l1_claude
  ```
- **Step-by-Step Telemetry**:
  1. **Stage 0 (No-Skill Rollout on `level1-026-gelu`)**:
     - Without an optimization Skill, `ClaudeCodeAgent` (`@anthropic-ai/claude-code` `2.1.332`) spent all 10 turns building standalone scratch experiments in `/workspace/exp/kernels.cu`, broke its `PYBIND11_MODULE` `m.def` registration via `sed`, and never wrote `/workspace/model_new.py`, yielding `reward=0.0` (`score_100=0.0`, `198,979` input tokens, `11,936` output tokens).
  2. **`SkillAdam` Stage-0 Initialization & Evolving Issue Tracker (`EIT.json`, `b_1 = 4`)**:
     - The `SkillAdam` Failure Reflector extracted 4 issues into `EIT.json`, targeting:
       1. `"Final candidate missing at /workspace/model_new.py after scratch experiments"`
       2. `"CUDA binding list referenced an undefined symbol introduced by sed-based m.def insertion"`
       3. `"No enforced fallback to a correct final-path implementation after custom extension build failures"`
     - Optimizer LLM usage: `3` calls (`12,789` input tokens, `17,357` output tokens).
  3. **Step 1 (`v1` Evolved Skill on `level1-026-gelu`)**:
     - Guided by the evolved `SKILL.md` (`v1`), `ClaudeCodeAgent` immediately wrote `/workspace/model_new.py` first (`gelu_vec4_kernel` with `float4` vectorization and `UNROLL=4`), verified compilation and numerical equivalence via `kb-eval compile` and `kb-eval check`, and achieved **`compiled=true`, `correctness=true`, `ref_eager_ms=9.50 ms` $\rightarrow$ `kernel_ms=9.37 ms` (`1.0139x` speedup, `1.398 TB/s`), `reward=0.752498` (`score_100=75.25`, `+75.25` gain over Stage 0)**!

---

### 3.6 Experiment 6: `RRSI` × `Pi Coding Agent` (`0.74.2`) · Level 1 (`level1-040-layernorm`)

- **Command**:
  ```bash
  uv run rsi_bridge/run_rsi_kernelbench.py \
    --method rrsi \
    --harness pi \
    --model penguin-go/deepseek-flash \
    --level 1 \
    --train-tasks level1-040-layernorm \
    --regime inplace_self_evolve \
    --rounds 1 \
    --gpus 0 \
    --output-dir jobs/exp6_rrsi_l1_pi
  ```
- **Step-by-Step Telemetry**:
  1. **Step 0 (`H_0` Initial Harness Evaluation on `level1-040-layernorm`)**:
     - `PiAgent` (`@earendil-works/pi-coding-agent` `0.74.2`) identified that PyTorch's native `nn.LayerNorm` over `normalized_shape=(64, 256, 256)` (`batch_size=16`) only launches `16` thread blocks across `108` A100 SMs (`10.20 ms`, `~74 GB/s`).
     - It authored a 3-stage split-reduction CUDA C++ kernel (`partial_stats` with `2,048` blocks + `finalize_stats` in `fp64` + `apply_norm` with `float4` vectorization), achieving **`ref_eager_ms=10.20 ms` $\rightarrow$ `kernel_ms=0.624 ms` (`16.3462x` speedup, `1.34 TB/s` = `87%` of A100 peak HBM2e bandwidth)** and **`reward=1.0` (`score_100=100.00`, `fast_0=1, fast_1=1, fast_2=1`)** in just `6` LLM calls (`45,312` input tokens, `7,362` output tokens, `212.93s`)!
  2. **RRSI Three-Lens Analyst, Proposer & Leakage Critic (`5` LLM calls, `11,325` in / `32,920` out)**:
     - Proposed two edits (`C1` in `skill`: nested `skills/perf-evidence/SKILL.md` with run-scoped evidence rules; `C2` in `control_flow`: disjunctive budget-aware stop rule), which passed all 7 Critic checks (`verdict: "accept"`).
  3. **Step 1 (`v1` Screened Candidate Evaluation & Algorithm 2 Token-Cost Regularization)**:
     - Candidate `v1` also achieved **`reward=1.0` (`score_100=100.00`, `15.6832x` speedup, `10.10 ms` $\rightarrow$ `0.644 ms`, `fast_2=1`)**, but required `9` LLM calls and `177,981` input tokens (`+276%` token cost, $\Delta C = +2.7605$).
     - **RRSI Algorithm 2 Selection**: Because $\Delta S = 0.0$ lies inside the noise band while token cost increased ($\Delta C = +2.7605 > 0 \Rightarrow \texttt{cost\_ok=false}$), Algorithm 2 rejected `v1` (`failed_shaped_inside_noise_band(val=-40.9079 > 0, nu=1)`) and retained the `3.9×` more token-efficient `H_0` (`45,312` input tokens, `16.3462x` speedup, `score_100=100.00`) as `frozen_agent_state.tar.gz`.

---

### 3.7 Experiment 7: `SkillOpt` × `PenguinHarness` (`0.2.20`) · Level 1 Multi-Task & Multi-Round (`rounds=2`)

- **Command**:
  ```bash
  python3 rsi_bridge/run_rsi_kernelbench.py \
    --method skillopt \
    --harness penguin \
    --model penguin-go/deepseek-flash \
    --level 1 \
    --train-tasks level1-021-sigmoid level1-022-tanh \
    --test-tasks level1-025-swish \
    --rounds 2 \
    --max-turns 14 \
    --gpus 0 \
    --output-dir jobs/exp7_skillopt_l1_penguin_r2
  ```
- **Step-by-Step Telemetry**:
  1. **Step 0 (`v0` Baseline Skill on 2 Train Tasks)**:
     - `level1-021-sigmoid`: `0.9835x` speedup (`9.52 ms` $\rightarrow$ `9.68 ms`), `reward=0.747012` (`74.70`).
     - `level1-022-tanh`: `0.9958x` speedup (`9.51 ms` $\rightarrow$ `9.55 ms`), `reward=0.749242` (`74.92`).
     - Train Mean: **`74.81`** (`0.9896x` geometric mean speedup).
  2. **Step 1 (`v1` Fast Update, $L_1 = 3$)**:
     - Both Train tasks improved (`level1-021-sigmoid`: `75.41` / `1.0226x`; `level1-022-tanh`: `75.39` / `1.0215x`), raising Train Mean to **`75.40`** (`1.0220x` geo speedup, `fast_1_rate=1.0`, **Accepted**).
  3. **Step 2 (`v2` Fast Update, $L_2 = 2$ & `v2_slow` Epoch-Boundary Slow/Meta Consolidation)**:
     - `v2` scored `75.36` (`1.0198x`, Rejected vs `v1` `75.40`).
     - `v2_slow` ran its dedicated Train selection gate (`measurement_role="slow_comparison"`), scoring `75.03` (`1.0012x`, Rejected vs `v1`).
     - Frozen Skill retained: **`v1`**.
  4. **Held-Out Test Evaluation (`level1-025-swish`)**:
     - **Baseline (`v0`)**: `ref_eager_ms=23.5 ms` $\rightarrow$ `kernel_ms=9.60 ms` (**`2.4479x` speedup**), `reward=0.946429` (**`94.64`**).
     - **Final (`v1`)**: `score_100=0.00` because `/workspace/model_new.py` triggered the verifier's static inheritance check (`Contains 'pass' statement (inheritance bypass)`), highlighting why `kb-eval` and `/tests/verify_kernel.py` static checks must share identical rules.

---

### 3.8 Experiment 8: `SkillAdam` × `Codex` (`0.172.0`) · Level 2 Multi-Task & Multi-Round (`rounds=2`, `12m`)

- **Command**:
  ```bash
  python3 rsi_bridge/run_rsi_kernelbench.py \
    --method skilladam --harness codex --model penguin-go/deepseek-flash \
    --level 2 --train-tasks level2-001-conv2d-relu-biasadd level2-004-conv2d-mish-mish \
    --test-tasks level2-009-matmul-subtract-multiply-relu \
    --rounds 2 --run-timeout 12m --max-turns 14 --gpus 0 \
    --output-dir jobs/exp8_skilladam_l2_codex_r2_v2
  ```
- **Step-by-Step Telemetry** (`started_at_utc=2026-11-28T10:40:03Z`, `total_experiment_wall_seconds=7389.4s`):
  1. **Stage 0 (`no-skill`) $\rightarrow$ `v0` (`Initial Skill`)**:
     - `no-skill`: `33.68` (`0.00` on `level2-001`, `67.36` on `level2-004`; peak GPU `100%`, peak VRAM `14,173 MiB`).
     - `v0`: **`61.52`** (`60.58` + `62.45`, **`+27.84`** over no-skill; `kernel_peak_vram_mb=3,040.69 MB`).
  2. **Round 1 (`v1`) & Round 2 (`v2`)**:
     - `v1`: **`62.89`** (`65.67` + `60.11`, **Accepted**, `batch_variance=0.002767`).
     - `v2`: `29.05` (`58.09` + `0.00`, Rejected, `batch_variance=0.137953`); **`v1`** retained as frozen state.
  3. **Held-Out Test (`level2-009-matmul-subtract-multiply-relu`)**:
     - **Baseline (`no-skill`)**: `72.39` (`0.8603x` speedup, `830.47s`, peak VRAM `1,539 MiB`).
     - **Final (`v1` Frozen Skill)**: **`100.00`** (**`7.4054x` speedup**, **`+27.61`**, `440.88s`, peak GPU `99%`, `kernel_peak_vram_mb=553.16 MB`).

---

### 3.9 Experiment 9: `RRSI` × `DSH` · Level 1 Multi-Task, Repeated Calibration & Multi-Round (`rounds=2`, `calib=2`)

- **Command**:
  ```bash
  python3 rsi_bridge/run_rsi_kernelbench.py \
    --method rrsi --harness dsh --model penguin-go/deepseek-flash \
    --level 1 --train-tasks level1-019-relu level1-026-gelu \
    --test-tasks level1-020-leakyrelu \
    --rounds 2 --calibration-runs 2 --run-timeout 15m --max-turns 14 --gpus 0 \
    --output-dir jobs/exp9_rrsi_l1_dsh_r2
  ```
- **Step-by-Step Telemetry** (`started_at_utc=2026-11-28T12:43:13Z`, `total_experiment_wall_seconds=6642.09s`):
  1. **Step 0 (`H_0` + Repeated Noise Calibration)**:
     - `H_0` Train Mean: **`83.17`** (`1.4687x` geo speedup; `90.97` on `level1-019-relu`, `75.37` on `level1-026-gelu`; `dsh` prompt-cache hit `95.8%`).
     - Repeated Calibration (`calib_runs=2`): `method="repeated_evaluations"`, `evaluation_means=[0.831673, 0.75203]`, `sd_null=0.079643`, `delta=0.159287`.
  2. **Round 1 (`v1`) & Round 2 (`v2`)**:
     - `v1` (`75.27`, `delta_C=+0.4095`) and `v2` (`75.39`, `delta_C=+0.2164`, triggered under `sigma_t=1` exploration) were both cost-rejected inside the noise band by Algorithm 2, retaining **`H_0` (`v0`)**.
  3. **Held-Out Test (`level1-020-leakyrelu`)**:
     - **Baseline (`H_0`)**: `75.25` (`1.0139x`) $\rightarrow$ **Final (`v0`)**: `75.27` (`1.015x`, `+0.02`; peak GPU `100%`, peak VRAM `39,415 MiB` / `18,935 MiB`, `kernel_peak_vram_mb=12,288.0 MB`).

---

### 3.10 Experiment 10: `SkillOpt` × `Pi Coding Agent` (`0.74.2`) · Level 2 Benchmark Resolver (`level2-rep-train`)

- **Command**:
  ```bash
  python3 rsi_bridge/run_rsi_kernelbench.py \
    --method skillopt --harness pi --model penguin-go/deepseek-flash \
    --train-benchmark penguinharness-benchmark-kernelbench-level2-rep-train \
    --max-train-tasks 1 --regime inplace_self_evolve \
    --rounds 1 --run-timeout 15m --max-turns 14 --gpus 0 \
    --output-dir jobs/exp10_skillopt_l2_pi
  ```
- **Step-by-Step Telemetry** (`started_at_utc=2026-11-28T14:33:55Z`, `total_experiment_wall_seconds=2065.79s`):
  1. **Step 0 (`v0` Baseline on `level2-002-convtranspose2d-biasadd-clamp-scaling-clamp-divide`)**:
     - `score_100=0.00` (`991.45s`, peak GPU `100%`, peak VRAM `24,057 MiB`).
  2. **Step 1 (`v1` Evolved Skill)**:
     - **`score_100=94.47`** (**`2.4312x` speedup**, **`+94.47`**, `1,041.96s`, peak GPU `100%`, peak VRAM `8,705 MiB`, `kernel_peak_vram_mb=2,560.28 MB`, **Accepted**), validating `--train-benchmark` resolution and RFC-0002 export.

---

### 3.11 Experiment 11: Official PenguinHarness Plugin (`@penguinharness/skillopt-rsi-toolkit` `0.2.19-rc.1`) · Native Server Verification

Executed directly inside an isolated PenguinHarness `v0.2.20` server (`penguin plugin install @penguinharness/skillopt-rsi-toolkit`) with RFC-0001 packages staged in `system_agent/app/data/benchmark/` and `kb_target` as the target Agent (`max_turns=14`, `run_timeout=15m`, `-n 1`):
1. **Step 0 (`v0`) & Step 1 (`v1`)**: Both ended at `max_turns=14` (`0.00`) with `Candidate file not found at /workspace/model_new.py` because without `time_budget_note` the agent spent turns inspecting `/opt/kernelbench/` internals and `/tmp` scripts.
2. **Official SkillOpt Reflection (`v2`, Accepted)**: Diagnosed the exact failure mode from the real traces and added three rules (*produce a candidate before optimizing*, *keep turn-budget checkpoints*, *use `kb-eval` as documented without reverse-engineering `/opt`*). Re-evaluation (`s1r-cand-v2`) jumped from **`0.00` $\rightarrow$ `74.55`** (`+74.55`, **Accepted**).
3. **Held-Out Test (`CASE-005-level1-040-layernorm`) & `scoreboard.yaml`**:
   - **`baseline`**: `score=100.00`, `16.26x` speedup, `cost=$0.028449`, `duration_ms=310975`.
   - **`final` (`v2026.11.28.3`)**: `score=100.00`, `10.10x` speedup, `cost=$0.014694`, `duration_ms=389389` (both entries written to `scoreboard.yaml`).
4. **Repository Fixes Applied Directly From Exp 11 Findings**:
   - Preserved neutral `instruction.md` across all 250 tasks (without baking RSI-discoverable strategies such as scratchpad avoidance or `/opt/` rules into the baseline prompt).
   - Added a neutral Sec D-style `time_budget_note` to `job.yaml` and `statement/README.md` alongside the calibrated `max_turns: 100` (`15m` L1 / `25m` L2-L3).
