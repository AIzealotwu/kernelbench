#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "pyyaml>=6.0",
# ]
# ///
"""
Official RSI (`skillopt`, `skilladam`, `rrsi`) × Multi-Harness Runner for KernelBench on Harbor.

Executes genuine RSI optimization loops via Harbor 0.23.0 (`uvx --from harbor==0.23.0 harbor run` or `harbor run`)
with zero hardcoded skill patches:
  1. `skillopt`  (`@penguinharness/skillopt-rsi-toolkit`: trajectory reflection + merge/rank + cosine edit budget L_t + slow/meta update)
  2. `skilladam` (`@penguinharness/skilladam-rsi-toolkit`: Stage-0 no-Skill initializer + Evolving Issue Tracker [EIT] + variance-adaptive hunk budget)
  3. `rrsi`      (`@penguinharness/rrsi-rsi-toolkit`: H_0 structured harness + noise calibration + Three-Lens Analyst + Proposer + Anti-Leakage Critic + Algorithm 2 selection + Pruner)

Supports 5 Agent Harnesses:
  - `penguin`     (`penguin_agent:PenguinAgent`)
  - `dsh`         (`dsh_agent:DSHAgent`)
  - `codex`       (`codex_agent:CodexAgent`)
  - `claude-code` (`claude_code_agent:ClaudeCodeAgent`)
  - `pi`          (`pi_agent:PiAgent`)

Supports both GPU allocation modes:
  - Scenario A (per-experiment GPU pinning): `--gpus 2` or `KB_GPU_ID=2` (defaults to `--gpus 0` single-GPU serial)
  - Scenario B (intra-experiment multi-GPU task pool): `--gpus 0,1,2,3`
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import hashlib
import json
import math
import os
import queue
import shutil
import subprocess
import sys
import tarfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from official_rsi_engines import (
    LLMOptimizerClient,
    RRSI_STRUCTURAL_COMPONENTS,
    SLOW_END_TAG,
    SLOW_START_TAG,
    build_rrsi_h0_files,
    extract_trial_evidence,
    package_multi_file_state_tar,
    rrsi_algorithm2_select,
    rrsi_calibrate_noise_band,
    run_rrsi_round_propose_and_screen,
    run_skilladam_initialize,
    run_skilladam_propose,
    run_skilladam_update_eit,
    run_skillopt_step,
    skilladam_variance_and_budget,
)

HARNESS_IMPORT_PATHS: dict[str, str] = {
    "penguin": "penguin_agent:PenguinAgent",
    "codex": "codex_agent:CodexAgent",
    "claude-code": "claude_code_agent:ClaudeCodeAgent",
    "dsh": "dsh_agent:DSHAgent",
    "pi": "pi_agent:PiAgent",
}

INITIAL_BASE_SKILL_MD = f"""---
name: kernelbench-optimization
description: "Baseline GPU kernel optimization workflow for NVIDIA A100 (sm_80) / H100 (sm_90) on KernelBench."
version: 2026.11.27.0
---

# KernelBench GPU Kernel Optimization Skill (v0 — Baseline)

1. Run `kb-eval info` first to inspect tensor shapes, data types, and reference PyTorch Eager latency on the active GPU.
2. Write custom GPU kernels in `/workspace/model_new.py` (`class ModelNew(nn.Module)`) using either inline CUDA C++ (`load_inline`) or Triton (`@triton.jit`).
3. Verify compilation and numerical correctness with `kb-eval compile` and `kb-eval check`, then benchmark with `kb-eval bench`.

{SLOW_START_TAG}
## Consolidated Slow-Update Guidance
- Keep `nn.Parameter` names and shapes aligned with `Model` so state dicts load cleanly across verification seeds.
{SLOW_END_TAG}
"""


@dataclass
class TrialMeasurement:
    task_slug: str
    reward: float
    score_100: float
    compiled: bool
    correctness: bool
    fast_0: int
    fast_1: int
    fast_2: int
    speedup_eager: float
    ref_eager_ms: float
    kernel_ms: float
    n_input_tokens: int
    n_output_tokens: int
    cost_usd: float
    wall_seconds: float
    trial_dir: str
    n_cache_tokens: int = 0
    llm_calls: int = 0
    error: str | None = None


def package_agent_state_tar(skill_markdown: str, agents_markdown: str, out_tar_path: Path) -> Path:
    """Create a PenguinHarness / Cross-Harness compatible `agent_state.tar.gz`."""
    return package_multi_file_state_tar(
        {
            "AGENTS.md": agents_markdown,
            "skills/kernelbench-optimization/SKILL.md": skill_markdown,
        },
        out_tar_path,
    )


def aggregate_measurements(trials: list[TrialMeasurement]) -> dict[str, Any]:
    if not trials:
        return {
            "n_tasks": 0,
            "mean_reward": 0.0,
            "mean_score_100": 0.0,
            "compiled_rate": 0.0,
            "correctness_rate_fast_0": 0.0,
            "fast_1_rate": 0.0,
            "fast_2_rate": 0.0,
            "geometric_mean_speedup_eager": 0.0,
            "total_input_tokens": 0,
            "total_output_tokens": 0,
            "total_cache_tokens": 0,
            "total_llm_calls": 0,
            "total_cost_usd": 0.0,
            "total_wall_seconds": 0.0,
        }
    n = len(trials)
    speedups = [max(t.speedup_eager, 1e-4) for t in trials if t.correctness and t.speedup_eager > 0]
    geo_speedup = math.exp(sum(math.log(s) for s in speedups) / len(speedups)) if speedups else 0.0
    return {
        "n_tasks": n,
        "mean_reward": round(sum(t.reward for t in trials) / n, 6),
        "mean_score_100": round(sum(t.score_100 for t in trials) / n, 2),
        "compiled_rate": round(sum(1 for t in trials if t.compiled) / n, 4),
        "correctness_rate_fast_0": round(sum(t.fast_0 for t in trials) / n, 4),
        "fast_1_rate": round(sum(t.fast_1 for t in trials) / n, 4),
        "fast_2_rate": round(sum(t.fast_2 for t in trials) / n, 4),
        "geometric_mean_speedup_eager": round(geo_speedup, 4),
        "total_input_tokens": sum(t.n_input_tokens for t in trials),
        "total_output_tokens": sum(t.n_output_tokens for t in trials),
        "total_cache_tokens": sum(t.n_cache_tokens for t in trials),
        "total_llm_calls": sum(t.llm_calls for t in trials),
        "total_cost_usd": round(sum(t.cost_usd for t in trials), 6),
        "total_wall_seconds": round(sum(t.wall_seconds for t in trials), 2),
        "per_task": [asdict(t) for t in trials],
    }


def resolve_harbor_cmd_prefix(harbor_bin: str | None) -> list[str]:
    """Return the Harbor invocation command (prefers uvx/harbor installed by uv)."""
    if harbor_bin:
        if harbor_bin.strip().startswith("uvx "):
            return harbor_bin.strip().split()
        return [harbor_bin]
    local_harbor = Path.home() / ".local" / "bin" / "harbor"
    if local_harbor.is_file():
        return [str(local_harbor)]
    which_harbor = shutil.which("harbor")
    if which_harbor:
        return [which_harbor]
    which_uvx = shutil.which("uvx") or str(Path.home() / ".local" / "bin" / "uvx")
    if Path(which_uvx).is_file():
        return [which_uvx, "--from", "harbor==0.23.0", "harbor"]
    return ["harbor"]


def resolve_install_bundle(penguin_version: str) -> str | None:
    """Locate an offline Penguin CLI bundle if present on the host."""
    env_bundle = os.environ.get("KB_INSTALL_BUNDLE")
    if env_bundle and Path(env_bundle).is_file():
        return str(Path(env_bundle).resolve())
    for candidate in (
        Path.home() / "workspace" / "cache" / "bundles" / f"penguin-{penguin_version}-linux-x64.tar.gz",
        Path.cwd() / "bundles" / f"penguin-{penguin_version}-linux-x64.tar.gz",
    ):
        if candidate.is_file():
            return str(candidate.resolve())
    return None


def run_harbor_trial(
    *,
    harbor_bin: str | None,
    data_repo_dir: Path,
    split_name: str,
    task_slug: str,
    harness: str,
    model_name: str,
    thinking: str,
    penguin_version: str,
    run_timeout: str,
    max_turns: int,
    agent_state_tar: Path | None,
    jobs_dir: Path,
    job_name: str,
    gpu_id: str = "0",
) -> TrialMeasurement:
    bench_id = f"penguinharness-benchmark-kernelbench-{split_name}"
    canonical_tasks_path = data_repo_dir / "canonical_tasks"
    if (canonical_tasks_path / task_slug).exists():
        tasks_path = canonical_tasks_path
    else:
        tasks_path = data_repo_dir / bench_id / "tasks"
    compose_path = data_repo_dir / "docker" / "gpu-compose.yaml"
    agent_import = HARNESS_IMPORT_PATHS[harness]

    cmd = [
        *resolve_harbor_cmd_prefix(harbor_bin),
        "run",
        "-p",
        str(tasks_path),
        "-i",
        task_slug,
        "-a",
        agent_import,
        "-m",
        model_name,
        "--extra-docker-compose",
        str(compose_path),
        "--agent-setup-timeout-multiplier",
        "2.5",
        "-k",
        "1",
        "-n",
        "1",
        "--job-name",
        job_name,
        "-o",
        str(jobs_dir),
        "-y",
    ]
    if harness == "penguin":
        budget_note = (
            f"Turn budget: you have at most {max_turns} LLM requests for this task. "
            f"Write a working `/workspace/model_new.py` (`class ModelNew(nn.Module)`) early (within your first 4 requests), "
            f"verify it with `kb-eval compile && kb-eval check && kb-eval bench`, and keep `/workspace/model_new.py` valid at all times."
        )
        cmd.extend(
            [
                "--ak",
                f"thinking={thinking}",
                "--ak",
                f"penguin_version={penguin_version}",
                "--ak",
                f"run_timeout={run_timeout}",
                "--ak",
                f"max_turns={max_turns}",
                "--ak",
                f"time_budget_note={budget_note}",
            ]
        )
        bundle = resolve_install_bundle(penguin_version)
        if bundle:
            cmd.extend(["--ak", f"install_bundle={bundle}"])
    elif harness in ("dsh", "claude-code"):
        cmd.extend(["--ak", f"max_turns={max_turns}"])

    if agent_state_tar is not None:
        cmd.extend(["--ak", f"agent_state_tar={agent_state_tar}"])

    env = os.environ.copy()
    env["KB_GPU_ID"] = str(gpu_id)
    adapter_dirs: list[str] = [str(data_repo_dir / "adapters")]
    if env.get("ADAPTER_DIR"):
        for p in env["ADAPTER_DIR"].split(":"):
            if p and p not in adapter_dirs:
                adapter_dirs.append(p)
    for fallback_dir in (
        str(data_repo_dir.parent / "penguin-harness-benchmark" / "agents"),
        str(Path.home() / "workspace" / "repos" / "penguin-harness-benchmark" / "agents"),
    ):
        if Path(fallback_dir).is_dir() and fallback_dir not in adapter_dirs:
            adapter_dirs.append(fallback_dir)
    existing_py = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = ":".join(adapter_dirs + ([existing_py] if existing_py else []))

    job_folder = jobs_dir / job_name
    existing_trials = sorted(job_folder.glob(f"{task_slug[:32]}__*")) if job_folder.exists() else []
    if existing_trials and (existing_trials[-1] / "verifier" / "reward.json").is_file():
        print(f"  [Harbor][GPU {gpu_id}] Reusing completed trial in {job_name} ...")
        wall_sec = 0.0
    else:
        t0 = time.time()
        print(f"  [Harbor][GPU {gpu_id}] Running {harness} ({model_name}) on {split_name}/{task_slug} -> job={job_name} ...")
        subprocess.run(cmd, cwd=str(data_repo_dir), env=env, check=False)
        wall_sec = round(time.time() - t0, 2)

    trial_dirs = sorted(job_folder.glob(f"{task_slug[:32]}__*")) if job_folder.exists() else []
    if not trial_dirs:
        return TrialMeasurement(
            task_slug=task_slug,
            reward=0.0,
            score_100=0.0,
            compiled=False,
            correctness=False,
            fast_0=0,
            fast_1=0,
            fast_2=0,
            speedup_eager=0.0,
            ref_eager_ms=0.0,
            kernel_ms=0.0,
            n_input_tokens=0,
            n_output_tokens=0,
            cost_usd=0.0,
            wall_seconds=wall_sec,
            trial_dir=str(job_folder),
            error="Trial directory not produced",
        )

    t_dir = trial_dirs[-1]
    res_file = t_dir / "result.json"
    kb_file = t_dir / "verifier" / "kernelbench_metrics.json"
    res_data = json.loads(res_file.read_text(encoding="utf-8")) if res_file.exists() else {}
    kb_data = json.loads(kb_file.read_text(encoding="utf-8")) if kb_file.exists() else {}

    rewards = ((res_data.get("verifier_result") or {}).get("rewards") or {})
    reward = float(rewards.get("reward", kb_data.get("reward", 0.0)) or 0.0)
    agent_res = res_data.get("agent_result") or {}
    agent_meta = agent_res.get("metadata") or {}
    if wall_sec == 0.0 and agent_meta.get("wall_seconds"):
        wall_sec = round(float(agent_meta["wall_seconds"]), 2)
    llm_calls = int(agent_meta.get("llm_calls") or agent_meta.get("turns") or agent_meta.get("requests") or 0)
    if llm_calls == 0:
        traj_file = t_dir / "agent" / "trajectory.json"
        dsh_events = t_dir / "agent" / "dsh_events.jsonl"
        if traj_file.exists():
            try:
                traj_data = json.loads(traj_file.read_text(encoding="utf-8"))
                llm_calls = sum(
                    1
                    for step in (traj_data.get("steps") or [])
                    if isinstance(step, dict) and step.get("source") == "agent"
                )
            except Exception:
                pass
        elif dsh_events.exists():
            llm_calls = sum(
                1 for line in dsh_events.read_text(encoding="utf-8", errors="replace").splitlines() if '"assistant":' in line
            )
        elif (t_dir / "agent" / "claude-code.txt").exists():
            cc_text = (t_dir / "agent" / "claude-code.txt").read_text(encoding="utf-8", errors="replace")
            llm_calls = sum(1 for line in cc_text.splitlines() if '"type":"assistant"' in line)
        elif (t_dir / "agent" / "pi.txt").exists():
            pi_text = (t_dir / "agent" / "pi.txt").read_text(encoding="utf-8", errors="replace")
            llm_calls = sum(1 for line in pi_text.splitlines() if '"type":"message_end"' in line and '"role":"assistant"' in line)

    return TrialMeasurement(
        task_slug=task_slug,
        reward=round(reward, 6),
        score_100=round(100.0 * reward, 2),
        compiled=bool(kb_data.get("compiled", False)),
        correctness=bool(kb_data.get("correctness", False)),
        fast_0=int(kb_data.get("fast_0", 0)),
        fast_1=int(kb_data.get("fast_1", 0)),
        fast_2=int(kb_data.get("fast_2", 0)),
        speedup_eager=float(kb_data.get("speedup_eager", 0.0)),
        ref_eager_ms=float(kb_data.get("ref_eager_ms", 0.0)),
        kernel_ms=float(kb_data.get("kernel_ms", 0.0)),
        n_input_tokens=int(agent_res.get("n_input_tokens") or 0),
        n_output_tokens=int(agent_res.get("n_output_tokens") or 0),
        cost_usd=float(agent_res.get("cost_usd") or 0.0),
        wall_seconds=wall_sec,
        trial_dir=str(t_dir),
        n_cache_tokens=int(agent_res.get("n_cache_tokens") or 0),
        llm_calls=llm_calls,
        error=kb_data.get("error"),
    )


def parse_gpu_ids(raw_gpus: str) -> list[str]:
    tokens = [tok.strip() for part in raw_gpus.split(",") for tok in part.split() if tok.strip()]
    return tokens or ["0"]


def apply_api_yaml_config(data_repo_dir: Path, api_config_path: str | None, model_arg: str) -> str:
    """Load host API/KEY.yaml (if present), inject non-placeholder API keys into os.environ, and resolve model alias."""
    candidates: list[Path] = []
    if api_config_path:
        candidates.append(Path(api_config_path).expanduser())
    if os.environ.get("KB_API_KEY_YAML"):
        candidates.append(Path(os.environ["KB_API_KEY_YAML"]).expanduser())
    candidates.extend(
        [
            Path.home() / "workspace" / "API" / "KEY.yaml",
            data_repo_dir / "API" / "KEY.yaml",
            Path.cwd() / "API" / "KEY.yaml",
        ]
    )
    cfg_file = next((p for p in candidates if p.is_file()), None)
    cfg: dict[str, Any] = {}
    if cfg_file is not None:
        try:
            import yaml  # type: ignore

            loaded = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                cfg = loaded
        except Exception:
            pass

    providers = cfg.get("providers") or {}
    env_map = {
        "penguin-go": "PENGUIN_GO_API_KEY",
        "deepseek": "DEEPSEEK_API_KEY",
        "google": "GEMINI_API_KEY",
        "openai": "OPENAI_API_KEY",
    }
    if isinstance(providers, dict):
        for prov_name, env_var in env_map.items():
            prov_info = providers.get(prov_name)
            if isinstance(prov_info, dict):
                raw_key = str(prov_info.get("api_key") or "").strip()
                if raw_key and not raw_key.startswith("${") and not raw_key.startswith("YOUR_"):
                    os.environ.setdefault(env_var, raw_key)

    builtin_aliases = {
        "deepseek-flash": "penguin-go/deepseek-flash",
        "deepseek-v4.1-flash": "penguin-go/deepseek-flash",
        "deepseek-v4.1-flash-1017": "penguin-go/deepseek-flash",
        "gemini-4-hydrogen": "penguin-go/gemini-4-hydrogen",
        "gpt-6.2-sol": "penguin-go/gpt-6.2-sol",
        "gemini-4-argon": "penguin-go/gemini-4-argon",
        "deepseek-v4-pro": "penguin-go/deepseek-v4-pro",
    }
    models_cfg = cfg.get("models") or {}
    if isinstance(models_cfg, dict) and "/" not in model_arg:
        entry = models_cfg.get(model_arg)
        if isinstance(entry, dict) and entry.get("provider") and entry.get("model_id"):
            return f"{entry['provider']}/{entry['model_id']}"
        for _, m_info in models_cfg.items():
            if isinstance(m_info, dict) and model_arg in (m_info.get("aliases") or []):
                if m_info.get("provider") and m_info.get("model_id"):
                    return f"{m_info['provider']}/{m_info['model_id']}"

    if "/" not in model_arg and model_arg in builtin_aliases:
        return builtin_aliases[model_arg]
    return model_arg


def run_harbor_trials_batch(
    *,
    tasks: list[str],
    gpu_ids: list[str],
    harbor_bin: str | None,
    data_repo_dir: Path,
    split_name: str,
    harness: str,
    model_name: str,
    thinking: str,
    penguin_version: str,
    run_timeout: str,
    max_turns: int,
    agent_state_tar: Path | None,
    jobs_dir: Path,
    job_prefix: str,
) -> list[TrialMeasurement]:
    """Run a batch of independent tasks either serially on 1 GPU (default) or in parallel across a multi-GPU slot pool."""
    if not tasks:
        return []
    if len(gpu_ids) <= 1:
        gid = gpu_ids[0] if gpu_ids else "0"
        return [
            run_harbor_trial(
                harbor_bin=harbor_bin,
                data_repo_dir=data_repo_dir,
                split_name=split_name,
                task_slug=t,
                harness=harness,
                model_name=model_name,
                thinking=thinking,
                penguin_version=penguin_version,
                run_timeout=run_timeout,
                max_turns=max_turns,
                agent_state_tar=agent_state_tar,
                jobs_dir=jobs_dir,
                job_name=f"{job_prefix}_{t}",
                gpu_id=gid,
            )
            for t in tasks
        ]

    slot_queue: queue.Queue[str] = queue.Queue()
    for gid in gpu_ids:
        slot_queue.put(gid)

    results: list[TrialMeasurement | None] = [None] * len(tasks)

    def _worker(idx: int, task_slug: str) -> None:
        gid = slot_queue.get()
        try:
            results[idx] = run_harbor_trial(
                harbor_bin=harbor_bin,
                data_repo_dir=data_repo_dir,
                split_name=split_name,
                task_slug=task_slug,
                harness=harness,
                model_name=model_name,
                thinking=thinking,
                penguin_version=penguin_version,
                run_timeout=run_timeout,
                max_turns=max_turns,
                agent_state_tar=agent_state_tar,
                jobs_dir=jobs_dir,
                job_name=f"{job_prefix}_{task_slug}",
                gpu_id=gid,
            )
        finally:
            slot_queue.put(gid)

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(gpu_ids)) as pool:
        futures = [pool.submit(_worker, i, t) for i, t in enumerate(tasks)]
        for fut in futures:
            fut.result()

    return [r for r in results if r is not None]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run Official RSI Methods (skillopt, skilladam, rrsi) × 5 Harnesses on KernelBench Harbor via uv"
    )
    parser.add_argument("--method", required=True, choices=["skillopt", "skilladam", "rrsi"])
    parser.add_argument("--harness", default="penguin", choices=list(HARNESS_IMPORT_PATHS.keys()))
    parser.add_argument("--model", default="penguin-go/deepseek-flash", help="<provider>/<model_id>")
    parser.add_argument("--thinking", default="max")
    parser.add_argument("--penguin-version", default="0.2.20")
    parser.add_argument("--run-timeout", default="15m")
    parser.add_argument("--max-turns", type=int, default=30)
    parser.add_argument("--rounds", type=int, default=1, help="Number of RSI evolution rounds on Train")
    parser.add_argument(
        "--regime",
        choices=["auto", "split_train_test", "inplace_self_evolve"],
        default="auto",
        help="Experimental regime: 'split_train_test' (evolve on train, evaluate on held-out test) or 'inplace_self_evolve'",
    )
    parser.add_argument("--level", type=int, choices=[1, 2, 3], default=1, help="KernelBench level (1, 2, or 3)")
    parser.add_argument(
        "--split-mode",
        choices=["manual_tasks", "full_no_split", "rep35_no_split", "rep35_train_rest_test", "stratified", "custom_json"],
        default="manual_tasks",
        help="Automatic split resolution mode via harbor_kit/split_manager.py (or 'manual_tasks' to use --train-tasks / --test-tasks)",
    )
    parser.add_argument("--base-pool", choices=["full", "rep35"], default="rep35")
    parser.add_argument("--train-ratio", type=float, default=0.5)
    parser.add_argument("--sampling", choices=["deterministic", "seeded"], default="deterministic")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--custom-split", default=None)
    parser.add_argument("--kernelbench-repo", default="../KernelBench")
    parser.add_argument("--train-tasks", nargs="+", default=["level1-019-relu"])
    parser.add_argument("--test-tasks", nargs="*", default=["level1-026-gelu"])
    parser.add_argument("--max-train-tasks", type=int, default=None)
    parser.add_argument("--max-test-tasks", type=int, default=None)
    parser.add_argument(
        "--gpus",
        default=os.environ.get("KB_GPU_ID", "0"),
        help=(
            "GPU allocation mode (default: '0', single GPU serial). "
            "Scenario A (pin experiment to specific GPU): '--gpus 2' or 'KB_GPU_ID=2'. "
            "Scenario B (parallel tasks across multiple GPUs in one experiment): '--gpus 0,1,2,3'."
        ),
    )
    parser.add_argument("--data-repo-dir", default=None, help="Path to kernelbench repository root")
    parser.add_argument("--harbor-bin", default=None, help="Path to harbor executable (or 'uvx --from harbor==0.23.0 harbor')")
    parser.add_argument("--api-config", default=None, help="Optional path to host KEY.yaml")
    parser.add_argument("--output-dir", required=True, help="Output directory for RSI artifacts and reports")
    args = parser.parse_args()
    gpu_ids = parse_gpu_ids(args.gpus)

    if args.data_repo_dir:
        data_repo_dir = Path(args.data_repo_dir).resolve()
    else:
        data_repo_dir = Path(__file__).resolve().parent.parent

    args.model = apply_api_yaml_config(data_repo_dir, args.api_config, args.model)

    # Ensure penguin_agent.host_config is importable for LLMOptimizerClient
    for fallback_dir in (
        data_repo_dir.parent / "penguin-harness-benchmark" / "agents",
        Path.home() / "workspace" / "repos" / "penguin-harness-benchmark" / "agents",
    ):
        if fallback_dir.is_dir() and str(fallback_dir) not in sys.path:
            sys.path.insert(0, str(fallback_dir))

    if args.split_mode != "manual_tasks":
        harbor_kit_dir = data_repo_dir / "harbor_kit"
        sys.path.insert(0, str(harbor_kit_dir))
        from split_manager import discover_catalog, generate_split_spec  # type: ignore

        kb_source = Path(args.kernelbench_repo)
        if not (kb_source / "KernelBench").exists():
            kb_source = data_repo_dir
        catalog = discover_catalog(kb_source, levels=(args.level,))
        spec = generate_split_spec(
            catalog,
            split_mode=args.split_mode,
            base_pool=args.base_pool,
            train_ratio=args.train_ratio,
            sampling=args.sampling,
            seed=args.seed,
            levels=(args.level,),
            custom_json_path=Path(args.custom_split) if args.custom_split else None,
        )
        benches = spec["benchmarks"]
        if args.split_mode in ("full_no_split", "rep35_no_split"):
            only_key = next(iter(benches.keys()))
            args.train_tasks = [p["task_slug"] for p in benches[only_key]]
            args.test_tasks = []
            if args.regime == "auto":
                args.regime = "inplace_self_evolve"
        else:
            train_key = next((k for k in benches if k.endswith("-train")), None)
            test_key = next((k for k in benches if k.endswith("-test")), None)
            if train_key:
                args.train_tasks = [p["task_slug"] for p in benches[train_key]]
            if test_key:
                args.test_tasks = [p["task_slug"] for p in benches[test_key]]
            if args.regime == "auto":
                args.regime = "split_train_test"

    if args.regime == "inplace_self_evolve":
        args.test_tasks = []
    elif args.regime == "auto":
        args.regime = "split_train_test" if args.test_tasks else "inplace_self_evolve"

    if args.max_train_tasks is not None and args.max_train_tasks > 0:
        args.train_tasks = args.train_tasks[: args.max_train_tasks]
    if args.max_test_tasks is not None and args.max_test_tasks >= 0:
        args.test_tasks = args.test_tasks[: args.max_test_tasks]

    all_task_slugs = sorted(set(args.train_tasks) | set(args.test_tasks))
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs_dir = out_dir / "harbor_jobs"
    states_dir = out_dir / "states"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    states_dir.mkdir(parents=True, exist_ok=True)
    train_split_label = f"level{args.level}-train" if args.regime == "split_train_test" else f"level{args.level}"
    test_split_label = f"level{args.level}-test"

    llm = LLMOptimizerClient(args.model)
    base_agents_md = (
        f"# KernelBench Target Agent ({args.harness} · {args.method.upper()})\n\n"
        "Use `kb-eval info`, `kb-eval compile`, `kb-eval check`, `kb-eval bench`, and `kb-eval profile` "
        "to iteratively build and optimize `/workspace/model_new.py` on the active NVIDIA GPU.\n"
    )

    steps_history: list[dict[str, Any]] = []

    # -----------------------------------------------------------------------
    # Method 1: Official SkillOpt (`@penguinharness/skillopt-rsi-toolkit`)
    # -----------------------------------------------------------------------
    if args.method == "skillopt":
        current_skill = INITIAL_BASE_SKILL_MD
        v0_tar = package_agent_state_tar(current_skill, base_agents_md, states_dir / "state_v0_baseline.tar.gz")

        print(f"=== [SKILLOPT × {args.harness} · Level {args.level}] Step 0: Evaluating Initial State on {train_split_label} (GPUs: {','.join(gpu_ids)}) ===")
        train_v0_trials = run_harbor_trials_batch(
            tasks=args.train_tasks,
            gpu_ids=gpu_ids,
            harbor_bin=args.harbor_bin,
            data_repo_dir=data_repo_dir,
            split_name=train_split_label,
            harness=args.harness,
            model_name=args.model,
            thinking=args.thinking,
            penguin_version=args.penguin_version,
            run_timeout=args.run_timeout,
            max_turns=args.max_turns,
            agent_state_tar=v0_tar,
            jobs_dir=jobs_dir,
            job_prefix="step0_train",
        )
        best_train_agg = aggregate_measurements(train_v0_trials)
        best_skill = current_skill
        best_tar = v0_tar
        best_version = "v0"
        current_evidences = [extract_trial_evidence(t.trial_dir, t.task_slug, data_repo_dir) for t in train_v0_trials]

        steps_history.append(
            {
                "step": 0,
                "version": "v0",
                "curve_kind": "benchmark_score",
                "accepted": True,
                "method_state": {"stage": "initial_skill_evaluation"},
                "train_metrics": best_train_agg,
            }
        )

        rejected_buffer: list[dict[str, Any]] = []
        meta_guidance = "Prioritize fixing compilation, static checker compliance, numerical accuracy, and memory coalescing / occupancy."
        prev_epoch_skill = current_skill

        for r in range(1, args.rounds + 1):
            cand_version = f"v{r}"
            cand_skill, step_meta, meta_guidance = run_skillopt_step(
                step_idx=r,
                total_steps=args.rounds,
                current_skill_md=best_skill,
                rollout_evidences=current_evidences,
                rejected_buffer=rejected_buffer,
                meta_guidance=meta_guidance,
                previous_epoch_skill_md=prev_epoch_skill if r >= 2 else None,
                llm=llm,
                out_dir=out_dir,
                all_task_slugs=all_task_slugs,
            )
            cand_tar = package_agent_state_tar(cand_skill, base_agents_md, states_dir / f"state_{cand_version}_candidate.tar.gz")

            print(f"=== [SKILLOPT × {args.harness} · Level {args.level}] Step {r}: Evaluating Candidate {cand_version} on {train_split_label} (GPUs: {','.join(gpu_ids)}) ===")
            cand_trials = run_harbor_trials_batch(
                tasks=args.train_tasks,
                gpu_ids=gpu_ids,
                harbor_bin=args.harbor_bin,
                data_repo_dir=data_repo_dir,
                split_name=train_split_label,
                harness=args.harness,
                model_name=args.model,
                thinking=args.thinking,
                penguin_version=args.penguin_version,
                run_timeout=args.run_timeout,
                max_turns=args.max_turns,
                agent_state_tar=cand_tar,
                jobs_dir=jobs_dir,
                job_prefix=f"step{r}_train",
            )
            cand_agg = aggregate_measurements(cand_trials)
            cand_evidences = [extract_trial_evidence(t.trial_dir, t.task_slug, data_repo_dir) for t in cand_trials]

            accepted = cand_agg["mean_reward"] > best_train_agg["mean_reward"]
            if accepted:
                prev_epoch_skill = best_skill
                best_train_agg = cand_agg
                best_skill = cand_skill
                best_tar = cand_tar
                best_version = cand_version
                current_evidences = cand_evidences
            else:
                rejected_buffer.append(
                    {
                        "step": r,
                        "candidate_version": cand_version,
                        "candidate_mean_reward": cand_agg["mean_reward"],
                        "incumbent_mean_reward": best_train_agg["mean_reward"],
                        "step_meta": step_meta,
                    }
                )

            steps_history.append(
                {
                    "step": r,
                    "version": cand_version,
                    "curve_kind": "benchmark_score",
                    "accepted": accepted,
                    "retained_version": best_version,
                    "method_state": step_meta,
                    "train_metrics": cand_agg,
                }
            )

    # -----------------------------------------------------------------------
    # Method 2: Official SkillAdam (`@penguinharness/skilladam-rsi-toolkit`)
    # -----------------------------------------------------------------------
    elif args.method == "skilladam":
        print(f"=== [SKILLADAM × {args.harness} · Level {args.level}] Stage 0: No-Skill Rollout on {train_split_label} (GPUs: {','.join(gpu_ids)}) ===")
        stage0_trials = run_harbor_trials_batch(
            tasks=args.train_tasks,
            gpu_ids=gpu_ids,
            harbor_bin=args.harbor_bin,
            data_repo_dir=data_repo_dir,
            split_name=train_split_label,
            harness=args.harness,
            model_name=args.model,
            thinking=args.thinking,
            penguin_version=args.penguin_version,
            run_timeout=args.run_timeout,
            max_turns=args.max_turns,
            agent_state_tar=None,
            jobs_dir=jobs_dir,
            job_prefix="stage0_noskill",
        )
        stage0_agg = aggregate_measurements(stage0_trials)
        stage0_evidences = [extract_trial_evidence(t.trial_dir, t.task_slug, data_repo_dir) for t in stage0_trials]

        # Initialize Skill (v0) from Stage-0 trajectories & feedback
        init_skill = run_skilladam_initialize(
            stage0_evidences=stage0_evidences,
            llm=llm,
            out_dir=out_dir,
            all_task_slugs=all_task_slugs,
        )
        v0_tar = package_agent_state_tar(init_skill, base_agents_md, states_dir / "state_v0_initial_skill.tar.gz")

        best_train_agg = stage0_agg
        best_trials = stage0_trials
        best_skill = init_skill
        best_tar = v0_tar
        best_version = "v0"
        current_evidences = stage0_evidences

        steps_history.append(
            {
                "step": 0,
                "version": "v0",
                "curve_kind": "benchmark_score",
                "accepted": True,
                "method_state": {"stage": "stage0_no_skill_and_initializer"},
                "train_metrics": stage0_agg,
            }
        )

        eit_issues: list[dict[str, Any]] = []
        v_ema = 0.0
        edit_budget = 4

        for r in range(1, args.rounds + 1):
            cand_version = f"v{r}"
            cand_skill, proposal_info = run_skilladam_propose(
                iteration=r,
                current_skill_md=best_skill,
                rollout_evidences=current_evidences,
                eit_issues=eit_issues,
                edit_budget=edit_budget,
                llm=llm,
                out_dir=out_dir,
                all_task_slugs=all_task_slugs,
            )
            cand_tar = package_agent_state_tar(cand_skill, base_agents_md, states_dir / f"state_{cand_version}_candidate.tar.gz")

            print(f"=== [SKILLADAM × {args.harness} · Level {args.level}] Step {r}: Evaluating Candidate {cand_version} on {train_split_label} (GPUs: {','.join(gpu_ids)}) ===")
            cand_trials = run_harbor_trials_batch(
                tasks=args.train_tasks,
                gpu_ids=gpu_ids,
                harbor_bin=args.harbor_bin,
                data_repo_dir=data_repo_dir,
                split_name=train_split_label,
                harness=args.harness,
                model_name=args.model,
                thinking=args.thinking,
                penguin_version=args.penguin_version,
                run_timeout=args.run_timeout,
                max_turns=args.max_turns,
                agent_state_tar=cand_tar,
                jobs_dir=jobs_dir,
                job_prefix=f"step{r}_train",
            )
            cand_agg = aggregate_measurements(cand_trials)
            cand_evidences = [extract_trial_evidence(t.trial_dir, t.task_slug, data_repo_dir) for t in cand_trials]

            deltas = [c.reward - b.reward for c, b in zip(cand_trials, best_trials)]
            batch_var, v_ema, next_budget = skilladam_variance_and_budget(deltas, v_ema)
            accepted = cand_agg["mean_reward"] > best_train_agg["mean_reward"]

            eit_issues = run_skilladam_update_eit(
                iteration=r,
                previous_eit=eit_issues,
                current_evidences=current_evidences,
                candidate_evidences=cand_evidences,
                proposal_info=proposal_info,
                accepted=accepted,
                llm=llm,
                out_dir=out_dir,
                all_task_slugs=all_task_slugs,
            )

            method_meta = {
                "edit_budget_used": edit_budget,
                "batch_variance": batch_var,
                "ema_variance_V": v_ema,
                "next_adaptive_budget": next_budget,
                "eit_issue_count": len(eit_issues),
                "targeted_issues": proposal_info.get("targeted_issues") or [],
            }
            edit_budget = next_budget

            if accepted:
                best_train_agg = cand_agg
                best_trials = cand_trials
                best_skill = cand_skill
                best_tar = cand_tar
                best_version = cand_version
                current_evidences = cand_evidences

            steps_history.append(
                {
                    "step": r,
                    "version": cand_version,
                    "curve_kind": "benchmark_score",
                    "accepted": accepted,
                    "retained_version": best_version,
                    "method_state": method_meta,
                    "train_metrics": cand_agg,
                }
            )

    # -----------------------------------------------------------------------
    # Method 3: Official RRSI (`@penguinharness/rrsi-rsi-toolkit`)
    # -----------------------------------------------------------------------
    elif args.method == "rrsi":
        incumbent_files = build_rrsi_h0_files()
        v0_tar = package_multi_file_state_tar(incumbent_files, states_dir / "state_v0_H0.tar.gz")

        print(f"=== [RRSI × {args.harness} · Level {args.level}] Step 0: Evaluating H_0 on {train_split_label} (GPUs: {','.join(gpu_ids)}) ===")
        train_v0_trials = run_harbor_trials_batch(
            tasks=args.train_tasks,
            gpu_ids=gpu_ids,
            harbor_bin=args.harbor_bin,
            data_repo_dir=data_repo_dir,
            split_name=train_split_label,
            harness=args.harness,
            model_name=args.model,
            thinking=args.thinking,
            penguin_version=args.penguin_version,
            run_timeout=args.run_timeout,
            max_turns=args.max_turns,
            agent_state_tar=v0_tar,
            jobs_dir=jobs_dir,
            job_prefix="step0_train",
        )
        best_train_agg = aggregate_measurements(train_v0_trials)
        best_skill = incumbent_files["skills/rrsi-harness/SKILL.md"]
        best_tar = v0_tar
        best_version = "v0"
        incumbent_evidences = [extract_trial_evidence(t.trial_dir, t.task_slug, data_repo_dir) for t in train_v0_trials]

        calib = rrsi_calibrate_noise_band([[t.reward for t in train_v0_trials]])
        delta = float(calib["delta"])
        s_incumbent = float(best_train_agg["mean_reward"])
        c_incumbent = float(best_train_agg["total_input_tokens"] + best_train_agg["total_output_tokens"]) / max(len(train_v0_trials), 1)
        s_star = s_incumbent
        s_history = [s_incumbent]
        history_rows: list[dict[str, Any]] = []
        attribution_rows: list[dict[str, Any]] = []
        accepted_structural_components: set[str] = set()

        steps_history.append(
            {
                "step": 0,
                "version": "v0",
                "curve_kind": "benchmark_score",
                "accepted": True,
                "method_state": {"stage": "H0_and_noise_calibration", "calibration": calib},
                "train_metrics": best_train_agg,
            }
        )

        for r in range(1, args.rounds + 1):
            cand_version = f"v{r}"
            cand_files, round_info = run_rrsi_round_propose_and_screen(
                round_t=r - 1,
                total_rounds=args.rounds,
                incumbent_files=incumbent_files,
                incumbent_evidences=incumbent_evidences,
                history_rows=history_rows,
                attribution_rows=attribution_rows,
                s_history=s_history,
                delta=delta,
                llm=llm,
                out_dir=out_dir,
                all_task_slugs=all_task_slugs,
            )

            if cand_files is None:
                # Critic rejected after repairs: skip measurement
                for ed in round_info.get("edits") or []:
                    history_rows.append(
                        {
                            "t": r - 1,
                            "component": ed.get("component"),
                            "outcome": "critic_reject",
                            "delta_S": None,
                            "delta_C": None,
                        }
                    )
                s_history.append(s_incumbent)
                steps_history.append(
                    {
                        "step": r,
                        "version": cand_version,
                        "curve_kind": "benchmark_score",
                        "accepted": False,
                        "retained_version": best_version,
                        "method_state": round_info,
                        "train_metrics": best_train_agg,
                    }
                )
                continue

            cand_tar = package_multi_file_state_tar(cand_files, states_dir / f"state_{cand_version}_candidate.tar.gz")
            print(f"=== [RRSI × {args.harness} · Level {args.level}] Step {r}: Evaluating Screened Candidate {cand_version} on {train_split_label} (GPUs: {','.join(gpu_ids)}) ===")
            cand_trials = run_harbor_trials_batch(
                tasks=args.train_tasks,
                gpu_ids=gpu_ids,
                harbor_bin=args.harbor_bin,
                data_repo_dir=data_repo_dir,
                split_name=train_split_label,
                harness=args.harness,
                model_name=args.model,
                thinking=args.thinking,
                penguin_version=args.penguin_version,
                run_timeout=args.run_timeout,
                max_turns=args.max_turns,
                agent_state_tar=cand_tar,
                jobs_dir=jobs_dir,
                job_prefix=f"step{r}_train",
            )
            cand_agg = aggregate_measurements(cand_trials)
            cand_evidences = [extract_trial_evidence(t.trial_dir, t.task_slug, data_repo_dir) for t in cand_trials]

            s_cand = float(cand_agg["mean_reward"])
            c_cand = float(cand_agg["total_input_tokens"] + cand_agg["total_output_tokens"]) / max(len(cand_trials), 1)
            novelty = len(
                {
                    ed.get("component")
                    for ed in (round_info.get("edits") or [])
                    if ed.get("component") in RRSI_STRUCTURAL_COMPONENTS
                    and ed.get("component") not in accepted_structural_components
                }
            )

            sel = rrsi_algorithm2_select(
                s_cand=s_cand,
                c_cand=c_cand,
                s_incumbent=s_incumbent,
                c_incumbent=c_incumbent,
                s_star=s_star,
                delta=delta,
                novelty=novelty,
            )
            accepted = bool(sel["admissible"])
            outcome_label = "accepted" if accepted else "rejected"
            for ed in round_info.get("edits") or []:
                row = {
                    "t": r - 1,
                    "edit_id": ed.get("id") or f"C{r}",
                    "component": ed.get("component"),
                    "hypothesis": ed.get("hypothesis") or "",
                    "outcome": outcome_label,
                    "delta_S": sel["delta_S"],
                    "delta_C": sel["delta_C"],
                }
                history_rows.append(row)
                attribution_rows.append(row)

            if accepted:
                for ed in round_info.get("edits") or []:
                    comp = ed.get("component")
                    if comp in RRSI_STRUCTURAL_COMPONENTS:
                        accepted_structural_components.add(str(comp))
                incumbent_files = cand_files
                incumbent_evidences = cand_evidences
                s_incumbent = s_cand
                c_incumbent = c_cand
                s_star = max(s_star, s_cand)
                best_train_agg = cand_agg
                best_skill = cand_files["skills/rrsi-harness/SKILL.md"]
                best_tar = cand_tar
                best_version = cand_version

            s_history.append(s_incumbent)
            steps_history.append(
                {
                    "step": r,
                    "version": cand_version,
                    "curve_kind": "benchmark_score",
                    "accepted": accepted,
                    "retained_version": best_version,
                    "method_state": {
                        "directives": round_info["directives"],
                        "critic": round_info["critic"],
                        "edits": round_info["edits"],
                        "selection": sel,
                    },
                    "train_metrics": cand_agg,
                }
            )

    # Freeze best state
    frozen_tar = out_dir / "frozen_agent_state.tar.gz"
    shutil.copyfile(best_tar, frozen_tar)

    # Held-out Test Comparison (Baseline vs. Final Frozen State)
    baseline_test_agg: dict[str, Any] = {}
    final_test_agg: dict[str, Any] = {}
    if args.test_tasks:
        print(f"=== [{args.method.upper()} × {args.harness} · Level {args.level}] Evaluating Baseline vs. Final ({best_version}) on {test_split_label} (GPUs: {','.join(gpu_ids)}) ===")
        base_test_tar = v0_tar if args.method in ("skillopt", "rrsi") else None
        base_test_trials = run_harbor_trials_batch(
            tasks=args.test_tasks,
            gpu_ids=gpu_ids,
            harbor_bin=args.harbor_bin,
            data_repo_dir=data_repo_dir,
            split_name=test_split_label,
            harness=args.harness,
            model_name=args.model,
            thinking=args.thinking,
            penguin_version=args.penguin_version,
            run_timeout=args.run_timeout,
            max_turns=args.max_turns,
            agent_state_tar=base_test_tar,
            jobs_dir=jobs_dir,
            job_prefix="test_baseline",
        )
        final_test_trials = run_harbor_trials_batch(
            tasks=args.test_tasks,
            gpu_ids=gpu_ids,
            harbor_bin=args.harbor_bin,
            data_repo_dir=data_repo_dir,
            split_name=test_split_label,
            harness=args.harness,
            model_name=args.model,
            thinking=args.thinking,
            penguin_version=args.penguin_version,
            run_timeout=args.run_timeout,
            max_turns=args.max_turns,
            agent_state_tar=frozen_tar,
            jobs_dir=jobs_dir,
            job_prefix="test_final",
        )
        baseline_test_agg = aggregate_measurements(base_test_trials)
        final_test_agg = aggregate_measurements(final_test_trials)

    report = {
        "schema": "penguinharness-kernelbench-rsi-report/v2",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "method": args.method,
        "harness": args.harness,
        "agent_import_path": HARNESS_IMPORT_PATHS[args.harness],
        "model": args.model,
        "level": args.level,
        "regime": args.regime,
        "split_mode": args.split_mode,
        "gpus": gpu_ids,
        "hardware": f"{len(gpu_ids)}x NVIDIA A100-SXM4-40GB (sm_80, CUDA 12.4 / Driver 550.163.01)",
        "frozen_version": best_version,
        "frozen_agent_state_tar": str(frozen_tar),
        "frozen_skill_sha256": hashlib.sha256(best_skill.encode("utf-8")).hexdigest(),
        "optimizer_llm_usage": {
            "calls": llm.calls,
            "input_tokens": llm.total_input_tokens,
            "output_tokens": llm.total_output_tokens,
        },
        "train_tasks": args.train_tasks,
        "test_tasks": args.test_tasks,
        "steps": steps_history,
        "baseline": baseline_test_agg or steps_history[0]["train_metrics"],
        "final": final_test_agg or best_train_agg,
        "final_minus_baseline": round(
            (final_test_agg.get("mean_score_100", best_train_agg["mean_score_100"]))
            - (baseline_test_agg.get("mean_score_100", steps_history[0]["train_metrics"]["mean_score_100"])),
            2,
        ),
    }

    report_path = out_dir / "experiment_report.json"
    report_json = json.dumps(report, indent=2).replace(str(Path.home()), "$HOME") + "\n"
    report_path.write_text(report_json, encoding="utf-8")

    summary_md = f"""# KernelBench RSI Experiment Report: `{args.method.upper()}` × `{args.harness}`

- **RSI Method**: `{args.method}`
- **Target Harness**: `{args.harness}` (`{HARNESS_IMPORT_PATHS[args.harness]}`)
- **Model**: `{args.model}`
- **Hardware**: `1 × NVIDIA A100-SXM4-40GB (sm_80)` (GPUs: `{','.join(gpu_ids)}`)
- **Frozen Version**: `{best_version}` (`{frozen_tar}`)
- **Optimizer LLM Calls**: `{llm.calls}` (`{llm.total_input_tokens}` in / `{llm.total_output_tokens}` out tokens)
- **Baseline Score (0–100)**: `{report['baseline']['mean_score_100']}`
- **Final Score (0–100)**: `{report['final']['mean_score_100']}`
- **Gain (`final_minus_baseline`)**: `{report['final_minus_baseline']:+.2f}`
"""
    (out_dir / "experiment_summary.md").write_text(summary_md, encoding="utf-8")
    print(f"[Done] Saved RSI report to {report_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
