#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""
Prepare KernelBench Harbor tasks and split manifests via `uv run prepare.py`.

Examples:
    # Prepare or verify all 18 standard benchmark directories and 7 split manifests
    uv run prepare.py

    # Prepare from a specific upstream ScalingIntelligence/KernelBench checkout
    uv run prepare.py --kernelbench-repo ../KernelBench --split-mode all_standard
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "harbor_kit"))


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare or verify KernelBench Harbor tasks (`uv run prepare.py`)")
    parser.add_argument(
        "--kernelbench-repo",
        default=None,
        help="Path to upstream ScalingIntelligence/KernelBench repository (optional if canonical_tasks/ already exists)",
    )
    parser.add_argument(
        "--output-data-dir",
        default=str(REPO_ROOT),
        help="Target data repository directory (default: current repository root)",
    )
    parser.add_argument(
        "--output-packages-dir",
        default=None,
        help="Optional output directory for RFC-0001 packages/ (e.g., ../penguin-harness-benchmark/packages)",
    )
    parser.add_argument(
        "--split-mode",
        default=None,
        choices=[
            "all_standard",
            "full_no_split",
            "rep35_no_split",
            "probe12_no_split",
            "core50_no_split",
            "core100_no_split",
            "rep35_train_rest_test",
            "stratified",
            "custom_json",
        ],
        help="Optional split mode to re-materialize benchmark directories from canonical_tasks/",
    )
    args, extra = parser.parse_known_args()

    data_dir = Path(args.output_data_dir).resolve()
    canonical_dir = data_dir / "canonical_tasks"

    if (
        args.split_mode is not None
        or args.output_packages_dir is not None
        or (args.kernelbench_repo and (Path(args.kernelbench_repo) / "KernelBench").is_dir())
    ):
        import prepare_harbor_tasks  # type: ignore

        kb_repo = args.kernelbench_repo or str(data_dir)
        cmd_argv = [
            sys.argv[0],
            "--kernelbench-repo",
            kb_repo,
            "--output-data-dir",
            str(data_dir),
            "--split-mode",
            args.split_mode or "all_standard",
            *extra,
        ]
        if args.output_packages_dir:
            cmd_argv.extend(["--output-packages-dir", args.output_packages_dir])
        sys.argv = cmd_argv
        return prepare_harbor_tasks.main()

    # Verify already-vendored canonical tasks and split directories
    tasks = sorted(p.name for p in canonical_dir.iterdir() if p.is_dir()) if canonical_dir.is_dir() else []
    split_dirs = sorted(p.name for p in data_dir.glob("penguinharness-benchmark-kernelbench-*") if p.is_dir())
    split_manifests = sorted(p.name for p in (data_dir / "splits").glob("*.json")) if (data_dir / "splits").is_dir() else []
    summary = {
        "status": "ready",
        "canonical_tasks_count": len(tasks),
        "benchmark_directories_count": len(split_dirs),
        "split_manifests_count": len(split_manifests),
        "benchmark_directories": split_dirs,
        "split_manifests": split_manifests,
    }
    print(json.dumps(summary, indent=2))
    return 0 if tasks and split_dirs else 1


if __name__ == "__main__":
    raise SystemExit(main())
