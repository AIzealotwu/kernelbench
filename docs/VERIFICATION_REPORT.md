# KernelBench Harbor & Official RSI Verification Report (NVIDIA A100-SXM4-40GB)

## 1. Environment & Stack Summary

| Component | Verified Specification |
| :--- | :--- |
| **GPU Hardware** | `1 × NVIDIA A100-SXM4-40GB` (`sm_80`, 40 GB HBM2e, 108 SMs) |
| **Host NVIDIA Driver / CUDA** | Driver `550.163.01` (`nvidia` + `nvidia_uvm` active) · CUDA `12.4` |
| **Container Runtime Image** | `kernelbench-harbor:cu124-sm80` (`PyTorch 2.9.1+cu128`, `Triton 3.5.1`, `nvcc 12.4`, `ninja`) |
| **Evaluation Harness Runner** | `Harbor 0.23.0` (`uvx --from harbor==0.23.0 harbor run`) |
| **Target Agent Harnesses** | `penguin` (`penguin_agent:PenguinAgent`, Penguin CLI `0.2.20`) · `dsh` (`dsh_agent:DSHAgent`) · `codex` · `claude-code` · `pi` |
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
| **Exp 2** | `skilladam` | `dsh` (`dsh_agent:DSHAgent`) | Level 2 (`split_train_test`) | `0.00` $\rightarrow$ **`77.15`** (`+77.15`, Accepted) | `0.00x` $\rightarrow$ **`1.1227x`** (`30.2 ms` $\rightarrow$ `26.9 ms`) | Train Evolved (`v1` Frozen) | `7,947` / `8,278` |
| **Exp 3** | `rrsi` | `penguin` (`PenguinAgent` `0.2.20`) | Level 3 (`inplace_self_evolve`) | `83.06` (`H_0`) vs `81.69` (`v1`, Rejected by Alg. 2) | **`1.5007x`** (`10.70 ms` $\rightarrow$ `7.13 ms`) | **`83.06`** (`H_0` Retained) | `7,051` / `5,545` |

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
