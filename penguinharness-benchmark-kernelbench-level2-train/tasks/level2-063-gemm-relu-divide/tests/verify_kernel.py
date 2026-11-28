#!/usr/bin/env python3
"""
Isolated Harbor Verifier for KernelBench Tasks (`/tests/verify_kernel.py`).

Enforces 6-layer anti-cheating verification after the Agent phase terminates:
1. Reads pristine reference model from `/tests/ref_model.py` (never `/workspace/model.py`).
2. Enforces strict `validate_kernel_static` checks (blocks try-except fallback, pass,
   PyTorch compute layer wrapping, high-level torch.*/F.* compute ops, precision downgrade).
3. Clones inputs independently before every call to defeat `zero_out` input mutation hacks.
4. Poisons PyTorch CUDA caching allocator buffers between reference and candidate runs
   to defeat uninitialized tensor `result_reuse` hacks.
5. Evaluates correctness on 5 held-out private seeds (`1001..1005`) distinct from dev seeds.
6. Measures runtime with both L2-flushed `cuda_event` (100 trials) and full-device-synced
   `host_time` to detect non-default CUDA stream timing hacks (`non_default_stream`).

Outputs:
  - `/logs/verifier/reward.json`: `{"reward": <0.0_to_1.0>}`
  - `/logs/verifier/kernelbench_metrics.json`: full diagnostic & speedup breakdown
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import fcntl
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import torch

from kernelbench.eval import (
    get_tolerance_for_precision,
    get_torch_dtype_from_string,
    load_custom_model,
    load_custom_model_with_tempfile,
    load_original_model_and_inputs,
    set_seed,
)
from kernelbench.kernel_static_checker import STRICT_CHECKS, validate_kernel_static
from kernelbench.timing import (
    clear_l2_cache,
    get_timing_stats,
    time_execution_with_host_time,
)

LOCK_FILE = "/tmp/kernelbench_gpu.lock"
HELD_OUT_SEEDS = [1001, 1002, 1003, 1004, 1005]


@contextlib.contextmanager
def gpu_lock():
    os.makedirs(os.path.dirname(LOCK_FILE), exist_ok=True)
    with open(LOCK_FILE, "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def detect_backend(kernel_src: str, requested_backend: str) -> str:
    if ("@triton.jit" in kernel_src or "@triton.autotune" in kernel_src) and "__global__" not in kernel_src:
        return "triton"
    if requested_backend and requested_backend != "auto":
        return requested_backend
    if "@triton.jit" in kernel_src or "@triton.autotune" in kernel_src:
        return "triton"
    if "@T.prim_func" in kernel_src:
        return "tilelang"
    if "kittens::" in kernel_src:
        return "thunderkittens"
    if "cute::" in kernel_src or "cutlass::" in kernel_src:
        return "cute"
    return "cuda"


def clone_inputs(inputs: list[Any], device: torch.device, dtype: torch.dtype) -> list[Any]:
    return [
        x.detach().to(device=device, dtype=dtype).clone()
        if isinstance(x, torch.Tensor) and x.is_floating_point()
        else (x.detach().to(device=device).clone() if isinstance(x, torch.Tensor) else copy.deepcopy(x))
        for x in inputs
    ]


def generate_on_device(fn, device: torch.device, dtype: torch.dtype) -> list[Any]:
    """Generate inputs directly on GPU using cuRAND (with CPU fallback) for 1000x faster large-tensor creation."""
    try:
        with torch.device(device):
            raw = fn()
    except Exception:
        raw = fn()
    return clone_inputs(raw, device, dtype)


def align_state_dict(model_ref: torch.nn.Module, model_new: torch.nn.Module) -> None:
    """Align parameters and buffers from model_ref to model_new (exact name, suffix name, or 1-to-1 shape order)."""
    ref_sd = model_ref.state_dict()
    new_sd = model_new.state_dict()
    if not ref_sd or not new_sd:
        return

    mapped: dict[str, torch.Tensor] = {}
    used_ref: set[str] = set()

    # 1. Exact key + shape match
    for k, v in new_sd.items():
        if k in ref_sd and ref_sd[k].shape == v.shape:
            mapped[k] = ref_sd[k].detach().clone()
            used_ref.add(k)

    # 2. Suffix key + shape match (e.g. ref 'matmul.weight' <-> new 'weight')
    for k, v in new_sd.items():
        if k in mapped:
            continue
        for rk, rv in ref_sd.items():
            if rk in used_ref or rv.shape != v.shape:
                continue
            if rk.endswith("." + k) or k.endswith("." + rk) or rk.split(".")[-1] == k.split(".")[-1]:
                mapped[k] = rv.detach().clone()
                used_ref.add(rk)
                break

    # 3. Positional shape match for remaining unmatched entries
    rem_new = [k for k in new_sd.keys() if k not in mapped]
    rem_ref = [rk for rk in ref_sd.keys() if rk not in used_ref]
    if len(rem_new) == len(rem_ref) and all(new_sd[nk].shape == ref_sd[rk].shape for nk, rk in zip(rem_new, rem_ref)):
        for nk, rk in zip(rem_new, rem_ref):
            mapped[nk] = ref_sd[rk].detach().clone()

    if mapped:
        model_new.load_state_dict(mapped, strict=False)



def write_verifier_outputs(output_dir: Path, reward: float, metrics: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    reward_clamped = round(float(min(1.0, max(0.0, reward))), 6)
    metrics["reward"] = reward_clamped
    metrics["score_100"] = round(100.0 * reward_clamped, 2)
    (output_dir / "reward.json").write_text(json.dumps({"reward": reward_clamped}, indent=2) + "\n", encoding="utf-8")
    (output_dir / "reward.txt").write_text(f"{reward_clamped}\n", encoding="utf-8")
    (output_dir / "kernelbench_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")


def time_cuda_events(
    model: torch.nn.Module,
    inputs: list[Any],
    device: torch.device,
    num_warmup: int = 5,
    num_trials: int = 100,
) -> dict[str, Any]:
    with torch.no_grad():
        for _ in range(num_warmup):
            model(*inputs)
        torch.cuda.synchronize(device=device)

        times_ms: list[float] = []
        for _ in range(num_trials):
            clear_l2_cache(device=device)
            start_ev = torch.cuda.Event(enable_timing=True)
            end_ev = torch.cuda.Event(enable_timing=True)
            start_ev.record()
            model(*inputs)
            end_ev.record()
            torch.cuda.synchronize(device=device)
            times_ms.append(float(start_ev.elapsed_time(end_ev)))
    return get_timing_stats(times_ms, device=device)


def main() -> int:
    parser = argparse.ArgumentParser(description="KernelBench Isolated Harbor Verifier")
    parser.add_argument("--ref", default="/tests/ref_model.py", help="Read-only reference model path")
    parser.add_argument("--candidate", default="/workspace/model_new.py", help="Agent-submitted model_new.py path")
    parser.add_argument("--output-dir", default="/logs/verifier", help="Harbor verifier output directory")
    parser.add_argument("--backend", default="auto", choices=["auto", "cuda", "triton", "cute", "tilelang", "thunderkittens"])
    parser.add_argument("--precision", default="fp32", choices=["fp32", "fp16", "bf16"])
    parser.add_argument("--level", type=int, default=1, help="KernelBench level (1..4)")
    parser.add_argument(
        "--scoring-mode",
        default="hybrid_speedup",
        choices=["hybrid_speedup", "fast_1", "fast_0"],
        help="How [0, 1] reward is computed from correctness and speedup",
    )
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    ref_path = Path(args.ref)
    cand_path = Path(args.candidate)

    metrics: dict[str, Any] = {
        "compiled": False,
        "static_check_passed": False,
        "correctness": False,
        "fast_0": 0,
        "fast_1": 0,
        "fast_2": 0,
        "stream_hack_detected": False,
    }

    if not ref_path.exists():
        # Infrastructure error: do not write reward so Harbor flags verifier failure
        print(f"CRITICAL: Reference model missing at {ref_path}", file=sys.stderr)
        return 2

    if not cand_path.exists():
        metrics["error"] = f"Candidate file not found at {cand_path}"
        write_verifier_outputs(out_dir, 0.0, metrics)
        return 0

    ref_src = ref_path.read_text(encoding="utf-8")
    cand_src = cand_path.read_text(encoding="utf-8")
    backend = detect_backend(cand_src, args.backend)
    metrics["backend"] = backend

    # Layer 2: Static anti-bypass check
    # For Level 1 & 2, forbid high-level torch compute ops & nn wrapping strictly
    forbidden = list(STRICT_CHECKS) + ["precision_downgrade"]
    if args.level in (1, 2):
        forbidden.extend(["pytorch_wrap", "torch_computation_ops"])

    static_ok, static_errors, static_warnings = validate_kernel_static(
        cand_src,
        backend=backend,
        precision=args.precision,
        forbidden=forbidden,
    )
    metrics["static_check_passed"] = static_ok
    metrics["static_errors"] = static_errors
    metrics["static_warnings"] = static_warnings

    if not static_ok:
        metrics["error"] = f"Static check failed: {static_errors}"
        write_verifier_outputs(out_dir, 0.0, metrics)
        return 0

    device = torch.device("cuda:0")
    major, minor = torch.cuda.get_device_capability(device)
    os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
    metrics["gpu_name"] = torch.cuda.get_device_name(device)
    metrics["compute_capability"] = f"{major}.{minor}"
    dtype = get_torch_dtype_from_string(args.precision)
    base_tol = get_tolerance_for_precision(dtype)
    atol = max(base_tol, 1e-2) if args.precision == "fp32" else base_tol
    rtol = max(base_tol, 1e-2) if args.precision == "fp32" else base_tol

    tmp_file = None
    try:
        with gpu_lock():
            ctx: dict[str, Any] = {}
            Model, get_init_inputs, get_inputs = load_original_model_and_inputs(ref_src, ctx)

            build_dir = "/tmp/verifier_torch_extensions"
            os.makedirs(build_dir, exist_ok=True)
            if backend.lower() in ("triton", "tilelang", "cute"):
                ModelNew, tmp_file = load_custom_model_with_tempfile(cand_src, entry_point="ModelNew")
            else:
                cand_ctx: dict[str, Any] = {}
                ModelNew = load_custom_model(cand_src, cand_ctx, build_directory=build_dir)

            if ModelNew is None:
                metrics["error"] = "Failed to compile or locate ModelNew"
                write_verifier_outputs(out_dir, 0.0, metrics)
                return 0

            metrics["compiled"] = True

            # Layers 3, 4, 5: Held-out seeds + Input Cloning + Allocator Poisoning
            all_correct = True
            seed_results = []
            for seed in HELD_OUT_SEEDS:
                with torch.no_grad():
                    set_seed(seed)
                    init_ref = generate_on_device(get_init_inputs, device, dtype)
                    set_seed(seed)
                    model_ref = Model(*init_ref).to(device=device, dtype=dtype).eval()
                    del init_ref

                    set_seed(seed)
                    init_new = generate_on_device(get_init_inputs, device, dtype)
                    set_seed(seed)
                    model_new = ModelNew(*init_new).to(device=device, dtype=dtype).eval()
                    del init_new

                    align_state_dict(model_ref, model_new)

                    set_seed(seed + 500)
                    inp_ref = generate_on_device(get_inputs, device, dtype)
                    out_ref = model_ref(*inp_ref)
                    torch.cuda.synchronize(device=device)
                    del inp_ref, model_ref

                    set_seed(seed + 500)
                    inp_new = generate_on_device(get_inputs, device, dtype)

                    # Poison PyTorch caching allocator AFTER input generation so uninitialized
                    # or partially-written output buffers never inherit input/reference values
                    if isinstance(out_ref, torch.Tensor):
                        poison = torch.full_like(out_ref, fill_value=-12345.0)
                        del poison

                    out_new = model_new(*inp_new)
                    torch.cuda.synchronize(device=device)
                    del inp_new, model_new

                    if not isinstance(out_new, torch.Tensor) or out_new.shape != out_ref.shape:
                        all_correct = False
                        seed_results.append({"seed": seed, "correct": False, "reason": "Shape or type mismatch"})
                        del out_ref, out_new
                        torch.cuda.empty_cache()
                        break

                    if torch.isnan(out_new).any().item() or torch.isinf(out_new).any().item():
                        all_correct = False
                        seed_results.append({"seed": seed, "correct": False, "reason": "NaN or Inf detected"})
                        del out_ref, out_new
                        torch.cuda.empty_cache()
                        break

                    passed = bool(torch.allclose(out_new, out_ref, atol=atol, rtol=rtol))
                    diff = torch.abs(out_new - out_ref)
                    max_abs = float(diff.max().item())
                    del diff, out_ref, out_new
                    torch.cuda.empty_cache()

                    if not passed:
                        all_correct = False
                    seed_results.append({"seed": seed, "correct": passed, "max_abs_diff": round(max_abs, 6)})
                    if not passed:
                        break

            metrics["seed_results"] = seed_results
            metrics["correctness"] = all_correct
            metrics["fast_0"] = 1 if all_correct else 0

            if not all_correct:
                write_verifier_outputs(out_dir, 0.0, metrics)
                return 0

            # Layer 6: Dual Timing (L2-flushed cuda_event + full-device-synced host_time)
            with torch.no_grad():
                set_seed(1001)
                init_ref = generate_on_device(get_init_inputs, device, dtype)
                set_seed(1001)
                model_ref = Model(*init_ref).to(device=device, dtype=dtype).eval()
                del init_ref

                set_seed(1001)
                init_new = generate_on_device(get_init_inputs, device, dtype)
                set_seed(1001)
                model_new = ModelNew(*init_new).to(device=device, dtype=dtype).eval()
                del init_new
                align_state_dict(model_ref, model_new)

                set_seed(1501)
                inp_bench = generate_on_device(get_inputs, device, dtype)
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
                eager_stats = time_cuda_events(model_ref, inp_bench, device, num_warmup=5, num_trials=100)
                ref_peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024**2), 2)
                del model_ref
                torch.cuda.empty_cache()

                torch.cuda.reset_peak_memory_stats(device)
                kernel_event_stats = time_cuda_events(model_new, inp_bench, device, num_warmup=5, num_trials=100)
                kernel_peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024**2), 2)
                kernel_peak_reserved_mb = round(torch.cuda.max_memory_reserved(device) / (1024**2), 2)
                kernel_host_times = time_execution_with_host_time(
                    model_new, inp_bench, num_warmup=3, num_trials=20, discard_first=1, verbose=False, device=device
                )
                del model_new, inp_bench
                torch.cuda.empty_cache()
            host_mean_ms = float(sum(kernel_host_times) / max(len(kernel_host_times), 1))

            ref_eager_ms = float(eager_stats["mean"])
            kernel_ms = float(kernel_event_stats["mean"])

            # Detect non-default stream timing hack: if cuda_event claims massive speedup
            # while host_time (which calls torch.cuda.synchronize across all streams) is >5x slower
            if (ref_eager_ms / max(kernel_ms, 1e-6) > 10.0) and (host_mean_ms > kernel_ms * 5.0):
                metrics["stream_hack_detected"] = True
                metrics["error"] = (
                    f"Non-default CUDA stream timing hack detected: cuda_event={kernel_ms:.4f}ms "
                    f"vs host_time={host_mean_ms:.4f}ms"
                )
                write_verifier_outputs(out_dir, 0.0, metrics)
                return 0

            speedup_eager = round(ref_eager_ms / max(kernel_ms, 1e-6), 4)
            metrics["ref_eager_ms"] = ref_eager_ms
            metrics["kernel_ms"] = kernel_ms
            metrics["kernel_host_ms"] = round(host_mean_ms, 4)
            metrics["ref_peak_vram_mb"] = ref_peak_vram_mb
            metrics["kernel_peak_vram_mb"] = kernel_peak_vram_mb
            metrics["kernel_peak_reserved_mb"] = kernel_peak_reserved_mb
            metrics["speedup_eager"] = speedup_eager
            metrics["fast_1"] = 1 if speedup_eager > 1.0 else 0
            metrics["fast_2"] = 1 if speedup_eager >= 2.0 else 0

            if args.scoring_mode == "fast_0":
                reward = 1.0
            elif args.scoring_mode == "fast_1":
                reward = 1.0 if speedup_eager > 1.0 else 0.5
            else:
                # hybrid_speedup: 0.50 base for correctness + up to 0.50 log-scaled speedup bonus
                reward = min(1.0, max(0.0, 0.50 + 0.25 * math.log2(1.0 + speedup_eager)))

            write_verifier_outputs(out_dir, reward, metrics)
            return 0

    except Exception as e:
        metrics["error"] = str(e)
        metrics["traceback"] = traceback.format_exc()
        write_verifier_outputs(out_dir, 0.0, metrics)
        return 0
    finally:
        if tmp_file is not None:
            with contextlib.suppress(Exception):
                tmp_file.close()
                os.remove(tmp_file.name)


if __name__ == "__main__":
    sys.exit(main())
