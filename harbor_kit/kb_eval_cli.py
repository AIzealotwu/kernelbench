#!/usr/bin/env python3
"""
kb-eval: In-container Multi-Turn Developer & Profiler CLI for KernelBench Agent Harnesses.

Designed to be called interactively across multiple turns by any Agent Harness
(PenguinHarness, Codex, Claude Code, DSH, Pi) inside the Harbor GPU container:
  - kb-eval info
  - kb-eval compile [model_new.py]
  - kb-eval check   [model_new.py] [--ref model.py] [--backend cuda|triton]
  - kb-eval bench   [model_new.py] [--ref model.py] [--backend cuda|triton]
  - kb-eval profile [model_new.py] [--ref model.py]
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

import numpy as np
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
from kernelbench.timing import clear_l2_cache, get_timing_stats

LOCK_FILE = "/tmp/kernelbench_gpu.lock"
DEV_SEEDS = [42, 43, 44]


@contextlib.contextmanager
def gpu_lock():
    """Ensure only one process runs CUDA compilation/timing on the A100 at a time."""
    os.makedirs(os.path.dirname(LOCK_FILE), exist_ok=True)
    with open(LOCK_FILE, "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def move_inputs(inputs: list[Any], device: torch.device, dtype: torch.dtype) -> list[Any]:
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
    return move_inputs(raw, device, dtype)


def align_state_dict(model_ref: torch.nn.Module, model_new: torch.nn.Module) -> None:
    """Align parameters and buffers from model_ref to model_new (exact name, suffix name, or 1-to-1 shape order)."""
    ref_sd = model_ref.state_dict()
    new_sd = model_new.state_dict()
    if not ref_sd or not new_sd:
        return

    mapped: dict[str, torch.Tensor] = {}
    used_ref: set[str] = set()

    for k, v in new_sd.items():
        if k in ref_sd and ref_sd[k].shape == v.shape:
            mapped[k] = ref_sd[k].detach().clone()
            used_ref.add(k)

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

    rem_new = [k for k in new_sd.keys() if k not in mapped]
    rem_ref = [rk for rk in ref_sd.keys() if rk not in used_ref]
    if len(rem_new) == len(rem_ref) and all(new_sd[nk].shape == ref_sd[rk].shape for nk, rk in zip(rem_new, rem_ref)):
        for nk, rk in zip(rem_new, rem_ref):
            mapped[nk] = ref_sd[rk].detach().clone()

    if mapped:
        model_new.load_state_dict(mapped, strict=False)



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


def configure_active_gpu_arch() -> None:
    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability(0)
        os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"


def load_candidate_class(kernel_src: str, backend: str, build_dir: str):
    configure_active_gpu_arch()
    os.makedirs(build_dir, exist_ok=True)
    if backend.lower() in ("triton", "tilelang", "cute"):
        ModelNew, tmp_file = load_custom_model_with_tempfile(kernel_src, entry_point="ModelNew")
        return ModelNew, tmp_file
    ctx: dict[str, Any] = {}
    ModelNew = load_custom_model(kernel_src, ctx, build_directory=build_dir)
    return ModelNew, None


def time_model_cuda_event(
    model: torch.nn.Module,
    inputs: list[Any],
    device: torch.device,
    num_warmup: int = 5,
    num_trials: int = 50,
) -> dict[str, Any]:
    with torch.no_grad():
        for _ in range(num_warmup):
            model(*inputs)
        torch.cuda.synchronize(device=device)

        elapsed_ms: list[float] = []
        for _ in range(num_trials):
            clear_l2_cache(device=device)
            start_ev = torch.cuda.Event(enable_timing=True)
            end_ev = torch.cuda.Event(enable_timing=True)
            start_ev.record()
            model(*inputs)
            end_ev.record()
            torch.cuda.synchronize(device=device)
            elapsed_ms.append(float(start_ev.elapsed_time(end_ev)))

    return get_timing_stats(elapsed_ms, device=device)


def cmd_info(args: argparse.Namespace) -> int:
    if not torch.cuda.is_available():
        print(json.dumps({"error": "CUDA is not available in this container"}, indent=2))
        return 1
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    info: dict[str, Any] = {
        "gpu_name": props.name,
        "compute_capability": f"{props.major}.{props.minor}",
        "multi_processor_count": props.multi_processor_count,
        "total_memory_gb": round(props.total_memory / (1024**3), 2),
        "max_threads_per_multi_processor": props.max_threads_per_multi_processor,
        "max_shared_memory_per_block_kb": round(props.shared_memory_per_block / 1024, 1),
        "l2_cache_size_mb": round(props.L2_cache_size / (1024**2), 1),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
    }
    ref_path = Path(args.ref)
    if ref_path.exists():
        ref_src = ref_path.read_text(encoding="utf-8")
        dtype = get_torch_dtype_from_string(args.precision)
        ctx: dict[str, Any] = {}
        Model, get_init_inputs, get_inputs = load_original_model_and_inputs(ref_src, ctx)
        with gpu_lock(), torch.no_grad():
            set_seed(42)
            init_inputs = generate_on_device(get_init_inputs, device, dtype)
            set_seed(42)
            inputs = generate_on_device(get_inputs, device, dtype)
            model_ref = Model(*init_inputs).to(device=device, dtype=dtype).eval()
            out = model_ref(*inputs)
            eager_stats = time_model_cuda_event(model_ref, inputs, device, num_warmup=5, num_trials=30)
            info["reference_model"] = {
                "input_shapes": [list(x.shape) if isinstance(x, torch.Tensor) else str(type(x)) for x in inputs],
                "output_shape": list(out.shape) if isinstance(out, torch.Tensor) else str(type(out)),
                "eager_mean_ms": eager_stats["mean"],
                "eager_std_ms": eager_stats["std"],
            }
    print(json.dumps(info, indent=2))
    return 0


def _forbidden_static_checks(level: int) -> list[str]:
    forbidden = list(STRICT_CHECKS) + ["precision_downgrade"]
    if level in (1, 2):
        forbidden.extend(["pytorch_wrap", "torch_computation_ops"])
    return forbidden


def cmd_compile(args: argparse.Namespace) -> int:
    src_path = Path(args.kernel)
    if not src_path.exists():
        print(json.dumps({"compiled": False, "error": f"File not found: {src_path}"}, indent=2))
        return 1
    kernel_src = src_path.read_text(encoding="utf-8")
    backend = detect_backend(kernel_src, args.backend)
    valid, errors, warnings = validate_kernel_static(
        kernel_src,
        backend=backend,
        precision=args.precision,
        forbidden=_forbidden_static_checks(args.level),
    )
    t0 = time.perf_counter()
    tmp_file = None
    try:
        with gpu_lock():
            ModelNew, tmp_file = load_candidate_class(kernel_src, backend, args.build_dir)
        compile_sec = round(time.perf_counter() - t0, 3)
        compiled = ModelNew is not None
        print(
            json.dumps(
                {
                    "compiled": compiled,
                    "backend": backend,
                    "compile_time_sec": compile_sec,
                    "static_check_valid": valid,
                    "static_errors": errors,
                    "static_warnings": warnings,
                },
                indent=2,
            )
        )
        return 0 if (compiled and valid) else 1
    except Exception as e:
        print(
            json.dumps(
                {
                    "compiled": False,
                    "static_check_valid": valid,
                    "static_errors": errors,
                    "static_warnings": warnings,
                    "compiler_exception": str(e),
                    "traceback": traceback.format_exc(),
                },
                indent=2,
            )
        )
        return 1
    finally:
        if tmp_file is not None:
            with contextlib.suppress(Exception):
                tmp_file.close()
                os.remove(tmp_file.name)


def run_check_or_bench(args: argparse.Namespace, measure_perf: bool) -> int:
    ref_path = Path(args.ref)
    src_path = Path(args.kernel)
    if not ref_path.exists() or not src_path.exists():
        print(json.dumps({"error": "Reference or candidate file missing"}, indent=2))
        return 1

    ref_src = ref_path.read_text(encoding="utf-8")
    kernel_src = src_path.read_text(encoding="utf-8")
    backend = detect_backend(kernel_src, args.backend)
    valid, errors, warnings = validate_kernel_static(
        kernel_src,
        backend=backend,
        precision=args.precision,
        forbidden=_forbidden_static_checks(args.level),
    )

    device = torch.device("cuda:0")
    dtype = get_torch_dtype_from_string(args.precision)
    tol = get_tolerance_for_precision(dtype)
    # Use KernelBench standard 1e-2 tolerance for fp32 custom kernels if needed
    atol = max(tol, 1e-2) if args.precision == "fp32" else tol
    rtol = max(tol, 1e-2) if args.precision == "fp32" else tol

    tmp_file = None
    try:
        with gpu_lock():
            ctx: dict[str, Any] = {}
            Model, get_init_inputs, get_inputs = load_original_model_and_inputs(ref_src, ctx)
            ModelNew, tmp_file = load_candidate_class(kernel_src, backend, args.build_dir)
            if ModelNew is None:
                print(json.dumps({"compiled": False, "error": "ModelNew class not found or failed to compile"}, indent=2))
                return 1

            trial_reports = []
            all_correct = True
            for seed in DEV_SEEDS:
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

                    set_seed(seed + 100)
                    inp_ref = generate_on_device(get_inputs, device, dtype)
                    out_ref = model_ref(*inp_ref)
                    torch.cuda.synchronize(device=device)
                    del inp_ref, model_ref

                    set_seed(seed + 100)
                    inp_new = generate_on_device(get_inputs, device, dtype)

                    # Poison caching allocator buffer AFTER input generation before running candidate
                    if isinstance(out_ref, torch.Tensor):
                        poison = torch.full_like(out_ref, fill_value=-9999.0)
                        del poison

                    out_new = model_new(*inp_new)
                    torch.cuda.synchronize(device=device)
                    del inp_new, model_new

                    if not isinstance(out_new, torch.Tensor) or out_ref.shape != out_new.shape:
                        all_correct = False
                        actual_desc = (
                            list(out_new.shape)
                            if isinstance(out_new, torch.Tensor)
                            else type(out_new).__name__
                        )
                        trial_reports.append(
                            {
                                "seed": seed,
                                "correct": False,
                                "reason": f"Shape or type mismatch: expected {list(out_ref.shape)}, got {actual_desc}",
                            }
                        )
                        del out_ref, out_new
                        torch.cuda.empty_cache()
                        break

                    has_nan = bool(torch.isnan(out_new).any().item() or torch.isinf(out_new).any().item())
                    passed = (not has_nan) and bool(torch.allclose(out_new, out_ref, atol=atol, rtol=rtol))
                    diff = torch.abs(out_new - out_ref)
                    max_abs = float(diff.max().item())
                    mean_abs = float(diff.mean().item())
                    del diff, out_ref, out_new
                    torch.cuda.empty_cache()

                    if not passed:
                        all_correct = False
                    trial_reports.append(
                        {
                            "seed": seed,
                            "correct": passed,
                            "has_nan_or_inf": has_nan,
                            "max_abs_diff": round(max_abs, 6),
                            "mean_abs_diff": round(mean_abs, 6),
                        }
                    )

            result: dict[str, Any] = {
                "compiled": True,
                "static_check_valid": valid,
                "static_errors": errors,
                "static_warnings": warnings,
                "correctness": all_correct,
                "trials": trial_reports,
            }

            if measure_perf and all_correct:
                with torch.no_grad():
                    set_seed(42)
                    init_ref = generate_on_device(get_init_inputs, device, dtype)
                    set_seed(42)
                    model_ref = Model(*init_ref).to(device=device, dtype=dtype).eval()
                    del init_ref

                    set_seed(42)
                    init_new = generate_on_device(get_init_inputs, device, dtype)
                    set_seed(42)
                    model_new = ModelNew(*init_new).to(device=device, dtype=dtype).eval()
                    del init_new
                    align_state_dict(model_ref, model_new)

                    set_seed(142)
                    inp_bench = generate_on_device(get_inputs, device, dtype)
                    eager_stats = time_model_cuda_event(model_ref, inp_bench, device, num_warmup=5, num_trials=50)
                    del model_ref
                    torch.cuda.empty_cache()

                    kernel_stats = time_model_cuda_event(model_new, inp_bench, device, num_warmup=5, num_trials=50)
                    del model_new, inp_bench
                    torch.cuda.empty_cache()

                speedup_eager = round(eager_stats["mean"] / max(kernel_stats["mean"], 1e-6), 4)
                est_reward = min(1.0, max(0.0, 0.50 + 0.25 * math.log2(1.0 + speedup_eager))) if valid else 0.0
                result["performance"] = {
                    "ref_eager_ms": eager_stats["mean"],
                    "kernel_ms": kernel_stats["mean"],
                    "kernel_std_ms": kernel_stats["std"],
                    "speedup_over_eager": speedup_eager,
                    "estimated_score_100": round(100.0 * est_reward, 2),
                }

            print(json.dumps(result, indent=2))
            return 0 if (all_correct and valid) else 1
    except Exception as e:
        print(
            json.dumps(
                {
                    "compiled": False,
                    "correctness": False,
                    "exception": str(e),
                    "traceback": traceback.format_exc(),
                },
                indent=2,
            )
        )
        return 1
    finally:
        if tmp_file is not None:
            with contextlib.suppress(Exception):
                tmp_file.close()
                os.remove(tmp_file.name)


def cmd_profile(args: argparse.Namespace) -> int:
    ref_path = Path(args.ref)
    src_path = Path(args.kernel)
    if not ref_path.exists() or not src_path.exists():
        print(json.dumps({"error": "Reference or candidate file missing"}, indent=2))
        return 1

    ref_src = ref_path.read_text(encoding="utf-8")
    kernel_src = src_path.read_text(encoding="utf-8")
    backend = detect_backend(kernel_src, args.backend)
    device = torch.device("cuda:0")
    dtype = get_torch_dtype_from_string(args.precision)
    tmp_file = None
    try:
        with gpu_lock(), torch.no_grad():
            ctx: dict[str, Any] = {}
            _, get_init_inputs, get_inputs = load_original_model_and_inputs(ref_src, ctx)
            ModelNew, tmp_file = load_candidate_class(kernel_src, backend, args.build_dir)
            set_seed(42)
            init_new = generate_on_device(get_init_inputs, device, dtype)
            set_seed(42)
            inp_new = generate_on_device(get_inputs, device, dtype)
            model_new = ModelNew(*init_new).to(device=device, dtype=dtype).eval()

            for _ in range(3):
                model_new(*inp_new)
            torch.cuda.synchronize(device=device)

            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                record_shapes=True,
            ) as prof:
                for _ in range(5):
                    model_new(*inp_new)
                torch.cuda.synchronize(device=device)

            table = prof.key_averages().table(sort_by="cuda_time_total", row_limit=15)
            print(table)
            return 0
    except Exception as e:
        print(f"Profiling error: {e}\n{traceback.format_exc()}", file=sys.stderr)
        return 1
    finally:
        if tmp_file is not None:
            with contextlib.suppress(Exception):
                tmp_file.close()
                os.remove(tmp_file.name)


def main() -> int:
    parser = argparse.ArgumentParser(description="KernelBench In-Container Multi-Turn Developer CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    for name in ("info", "compile", "check", "bench", "profile"):
        p = sub.add_parser(name)
        p.add_argument("kernel", nargs="?", default="/workspace/model_new.py", help="Path to candidate model_new.py")
        p.add_argument("--ref", default="/workspace/model.py", help="Path to reference model.py")
        p.add_argument("--backend", default="auto", choices=["auto", "cuda", "triton", "cute", "tilelang", "thunderkittens"])
        p.add_argument("--precision", default="fp32", choices=["fp32", "fp16", "bf16"])
        p.add_argument("--level", type=int, default=int(os.environ.get("KB_LEVEL", "0") or 0))
        p.add_argument("--build-dir", default="/root/.cache/torch_extensions/dev_build")

    args = parser.parse_args()
    if args.cmd == "info":
        return cmd_info(args)
    if args.cmd == "compile":
        return cmd_compile(args)
    if args.cmd == "check":
        return run_check_or_bench(args, measure_perf=False)
    if args.cmd == "bench":
        return run_check_or_bench(args, measure_perf=True)
    if args.cmd == "profile":
        return cmd_profile(args)
    return 1


if __name__ == "__main__":
    sys.exit(main())
