#!/usr/bin/env python3
"""
Measure and freeze PyTorch Eager & torch.compile (inductor default) baseline runtimes
on the local NVIDIA A100-SXM4-40GB GPU for the KernelBench Train and Test problems.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from kernelbench.timing import measure_ref_program_time
from split_manager import discover_catalog, generate_split_spec


def main() -> int:
    parser = argparse.ArgumentParser(description="Measure and freeze PyTorch reference baselines on active GPU")
    parser.add_argument("--kernelbench-repo", default=".", help="Path to upstream KernelBench repo (or current repo)")
    parser.add_argument("--output-dir", required=True, help="Directory to write baseline JSON files")
    parser.add_argument("--levels", default="1,2,3", help="Comma-separated KernelBench levels (default: 1,2,3)")
    parser.add_argument("--split-mode", default="rep35_no_split", choices=["full_no_split", "rep35_no_split"])
    parser.add_argument("--num-trials", type=int, default=50, help="Number of timing trials per problem")
    args = parser.parse_args()

    kb_repo = Path(args.kernelbench_repo)
    kb_root = kb_repo / "KernelBench"
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    levels = tuple(int(x.strip()) for x in args.levels.split(",") if x.strip())
    catalog = discover_catalog(kb_repo, levels=levels)
    spec = generate_split_spec(catalog, split_mode=args.split_mode, levels=levels)

    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(device)
    print(f"[Baseline] Measuring on GPU: {gpu_name}")

    eager_results: dict[str, dict] = {f"level{l}": {} for l in levels}
    compile_results: dict[str, dict] = {f"level{l}": {} for l in levels}
    eager_results["metadata"] = {"hardware": gpu_name}
    compile_results["metadata"] = {"hardware": gpu_name}

    for _, probs in spec["benchmarks"].items():
        for p in probs:
            level = int(p["level"])
            prob_id = int(p["problem_id"])
            fname = str(p["filename"])
            src_path = kb_root / f"level{level}" / fname
            if not src_path.is_file():
                src_path = kb_repo / "canonical_tasks" / str(p["task_slug"]) / "environment" / "model.py"
            ref_src = src_path.read_text(encoding="utf-8")
            prob_key = Path(fname).stem
            level_key = f"level{level}"
            print(f"  -> Measuring L{level} P{prob_id}: {prob_key} ...")

            eager_stat = measure_ref_program_time(
                ref_arch_name=prob_key,
                ref_arch_src=ref_src,
                num_warmup=5,
                num_trials=args.num_trials,
                use_torch_compile=False,
                device=device,
                verbose=False,
                precision="fp32",
            )
            compile_stat = measure_ref_program_time(
                ref_arch_name=prob_key,
                ref_arch_src=ref_src,
                num_warmup=5,
                num_trials=args.num_trials,
                use_torch_compile=True,
                torch_compile_backend="inductor",
                torch_compile_options="default",
                device=device,
                verbose=False,
                precision="fp32",
            )
            eager_results[level_key][prob_key] = eager_stat
            compile_results[level_key][prob_key] = compile_stat
            print(f"     Eager: {eager_stat.get('mean')} ms | Compile: {compile_stat.get('mean')} ms")

    eager_file = out_dir / "baseline_time_torch.json"
    compile_file = out_dir / "baseline_time_torch_compile_inductor_default.json"
    eager_file.write_text(json.dumps(eager_results, indent=2) + "\n", encoding="utf-8")
    compile_file.write_text(json.dumps(compile_results, indent=2) + "\n", encoding="utf-8")
    print(f"[Baseline] Saved:\n  - {eager_file}\n  - {compile_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
