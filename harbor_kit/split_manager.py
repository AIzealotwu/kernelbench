#!/usr/bin/env python3
"""
KernelBench Operator Taxonomy & Flexible Split Manager.

Supports:
1. Level-separated organization (`level1` = 100, `level2` = 100, `level3` = 50; total 250 core problems).
2. Two experimental regimes:
   - Regime A (`no_split` / in-place self-evolution):
     * `full_no_split`: Full 250 problems separated by level (`level1`: 100, `level2`: 100, `level3`: 50)
     * `rep35_no_split`: Official 35-problem representative subset separated by level (`level1-rep`: 18, `level2-rep`: 8, `level3-rep`: 9)
   - Regime B (`train_test` split for held-out generalization):
     * `stratified`: Operator-family stratified split on either `full` (250) or `rep35` (35) with configurable `--train-ratio` (e.g. 0.2, 0.5, 0.8).
       Supports two sampling modes:
       - `deterministic` (default): Fixed even-spacing stride within each operator family (zero randomness, 100% constant for a given ratio).
       - `seeded`: Reproducible pseudo-random sampling within each operator family controlled by `--seed`.
     * `rep35_train_rest_test`: Official 35 representative problems as Train (18 / 8 / 9), remaining 215 problems as Test (82 / 92 / 41).
     * `custom_json`: Load arbitrary user-defined problem ID lists from a JSON manifest.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Official Representative Subset IDs from ScalingIntelligence/KernelBench (src/kernelbench/dataset.py)
OFFICIAL_REP35_IDS: Dict[int, List[int]] = {
    1: [1, 3, 6, 18, 23, 26, 33, 36, 40, 42, 48, 54, 57, 65, 77, 82, 86, 87],
    2: [1, 2, 8, 18, 23, 28, 33, 43],
    3: [1, 5, 8, 11, 20, 21, 33, 38, 43],
}

# Nested Online Self-Evolution Tiers:
#   probe12 (4/4/4 = 12) ⊂ core50 (20/20/10 = 50) ⊂ core100 (40/40/20 = 100) ⊂ full250 (100/100/50)
#   and rep35 (18/8/9 = 35) ⊂ core50 (20/20/10 = 50)
ONLINE_PROBE12_IDS: Dict[int, List[int]] = {
    1: [1, 23, 57, 97],      # matmul, activation_softmax, convolution, scan_attention_loss
    2: [1, 2, 18, 33],       # conv2d_fusion, conv_transpose_fusion, matmul_fusion, gemm_fusion
    3: [1, 8, 28, 43],       # mlp, cnn, vision_transformer, attention_sequence_ssm
}

CORE50_ADDITIONS_FROM_REP35: Dict[int, Dict[str, int]] = {
    1: {"scan_attention_loss": 2},  # 18 + 2 = 20 (covers all 7 L1 families)
    2: {
        "conv2d_fusion": 3,         # 1 + 3 = 4
        "conv_transpose_fusion": 5, # 1 + 5 = 6
        "matmul_fusion": 2,         # 1 + 2 = 3
        "gemm_fusion": 2,           # 1 + 2 = 3
    },                              # 8 + 12 = 20 (covers all 6 L2 families)
    3: {"vision_transformer": 1},   # 9 + 1 = 10 (covers all 5 L3 families)
}

CORE100_FAMILY_TARGETS: Dict[int, Dict[str, int]] = {
    1: {
        "matmul": 7,
        "activation_softmax": 6,
        "normalization": 3,
        "pooling": 2,
        "reduction": 2,
        "convolution": 14,
        "scan_attention_loss": 6,
    },  # sum = 40
    2: {
        "conv2d_fusion": 8,
        "conv_transpose_fusion": 12,
        "conv3d_fusion": 5,
        "matmul_fusion": 7,
        "gemm_fusion": 7,
        "bmm_fusion": 1,
    },  # sum = 40
    3: {
        "mlp": 1,
        "cnn": 10,
        "vision_transformer": 2,
        "rnn": 4,
        "attention_sequence_ssm": 3,
    },  # sum = 20
}

# Operator family strata for Level 1 (100 problems)
LEVEL1_FAMILIES: List[Tuple[str, List[int]]] = [
    ("matmul", list(range(1, 19))),                       # 1..18 (18)
    ("activation_softmax", list(range(19, 33))),          # 19..32 (14)
    ("normalization", list(range(33, 41))),               # 33..40 (8)
    ("pooling", list(range(41, 47))),                     # 41..46 (6)
    ("reduction", [47, 48, 49, 51, 52, 53]),              # 47..49, 51..53 (6)
    ("convolution", [50] + list(range(54, 88))),          # 50, 54..87 (35)
    ("scan_attention_loss", list(range(88, 101))),        # 88..100 (13)
]

# Operator family strata for Level 3 (50 problems)
LEVEL3_FAMILIES: List[Tuple[str, List[int]]] = [
    ("mlp", [1, 2, 3]),                                   # 1..3 (3)
    ("cnn", list(range(4, 28))),                          # 4..27 (24)
    ("vision_transformer", list(range(28, 33))),          # 28..32 (5)
    ("rnn", list(range(33, 43))),                         # 33..42 (10)
    ("attention_sequence_ssm", list(range(43, 51))),      # 43..50 (8)
]


@dataclass
class ProblemMeta:
    level: int
    problem_id: int
    filename: str
    task_slug: str
    family: str
    in_official_rep35: bool


def slugify_problem(level: int, problem_id: int, filename: str) -> str:
    stem = Path(filename).stem
    name_part = re.sub(r"^\d+_", "", stem).strip("_").lower()
    name_part = re.sub(r"[^a-z0-9]+", "-", name_part).strip("-")
    return f"level{level}-{problem_id:03d}-{name_part}"


def classify_problem_family(level: int, problem_id: int, filename: str) -> str:
    if level == 1:
        for fam, ids in LEVEL1_FAMILIES:
            if problem_id in ids:
                return fam
        return "other_l1"
    elif level == 2:
        low = filename.lower()
        if "convtranspose" in low:
            return "conv_transpose_fusion"
        elif "conv3d" in low:
            return "conv3d_fusion"
        elif "conv2d" in low or "conv" in low:
            return "conv2d_fusion"
        elif "bmm" in low:
            return "bmm_fusion"
        elif "gemm" in low:
            return "gemm_fusion"
        elif "matmul" in low:
            return "matmul_fusion"
        return "other_l2_fusion"
    elif level == 3:
        for fam, ids in LEVEL3_FAMILIES:
            if problem_id in ids:
                return fam
        return "other_l3"
    return f"level{level}_general"


def discover_catalog(kernelbench_repo: Path, levels: Tuple[int, ...] = (1, 2, 3)) -> Dict[int, List[ProblemMeta]]:
    kb_root = kernelbench_repo / "KernelBench"
    catalog: Dict[int, List[ProblemMeta]] = {}
    if kb_root.exists():
        for lvl in levels:
            lvl_dir = kb_root / f"level{lvl}"
            if not lvl_dir.exists():
                continue
            rep_set = set(OFFICIAL_REP35_IDS.get(lvl, []))
            items: List[ProblemMeta] = []
            for py_file in sorted(lvl_dir.glob("*.py")):
                m = re.match(r"^(\d+)_", py_file.name)
                if not m:
                    continue
                pid = int(m.group(1))
                slug = slugify_problem(lvl, pid, py_file.name)
                fam = classify_problem_family(lvl, pid, py_file.name)
                items.append(
                    ProblemMeta(
                        level=lvl,
                        problem_id=pid,
                        filename=py_file.name,
                        task_slug=slug,
                        family=fam,
                        in_official_rep35=(pid in rep_set),
                    )
                )
            items.sort(key=lambda x: x.problem_id)
            catalog[lvl] = items
        return catalog

    # Fallback: load catalog from bundled splits/full_no_split.json when upstream KernelBench repo is absent
    candidate_manifests = [
        kernelbench_repo / "splits" / "full_no_split.json",
        Path(__file__).resolve().parent.parent / "splits" / "full_no_split.json",
        Path(__file__).resolve().parent / "splits" / "full_no_split.json",
    ]
    for manifest_path in candidate_manifests:
        if manifest_path.exists():
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            benches = data.get("benchmarks", {})
            for lvl in levels:
                raw_items = benches.get(f"level{lvl}", [])
                items = [
                    ProblemMeta(
                        level=int(it["level"]),
                        problem_id=int(it["problem_id"]),
                        filename=str(it["filename"]),
                        task_slug=str(it["task_slug"]),
                        family=str(it["family"]),
                        in_official_rep35=bool(it["in_official_rep35"]),
                    )
                    for it in raw_items
                ]
                items.sort(key=lambda x: x.problem_id)
                catalog[lvl] = items
            return catalog

    return catalog


def _select_stratum_indices(
    n: int,
    train_ratio: float,
    sampling: str = "deterministic",
    rng: Optional[random.Random] = None,
) -> Tuple[List[int], List[int]]:
    """
    Partition `n` sorted items in a single operator family into (train_indices, test_indices).
    - `deterministic`: Bresenham even-spacing selection so items are uniformly spaced across the sorted stratum.
      Zero randomness; identical across all machines/runs for a given `train_ratio`.
    - `seeded`: Pseudo-random draw of size `k_train` using isolated `rng`.
    """
    if n <= 0:
        return [], []
    if n == 1:
        # Single-item stratum goes to train if ratio >= 0.5 else test
        return ([0], []) if train_ratio >= 0.5 else ([], [0])

    k_train = int(round(n * train_ratio))
    k_train = max(1, min(n - 1, k_train))

    if sampling == "deterministic":
        # Evenly spaced indices across [0, n-1]
        train_idx = []
        for i in range(n):
            if int(math.floor((i + 1) * k_train / n)) > int(math.floor(i * k_train / n)):
                train_idx.append(i)
        # Guard rounding edge case
        while len(train_idx) < k_train:
            for i in range(n):
                if i not in train_idx:
                    train_idx.append(i)
                    break
        train_set = set(train_idx[:k_train])
        test_idx = [i for i in range(n) if i not in train_set]
        return sorted(train_set), test_idx
    elif sampling == "seeded":
        if rng is None:
            rng = random.Random(42)
        all_idx = list(range(n))
        train_set = set(rng.sample(all_idx, k_train))
        test_idx = [i for i in all_idx if i not in train_set]
        return sorted(train_set), test_idx
    else:
        raise ValueError(f"Unsupported sampling mode: {sampling}. Choose 'deterministic' or 'seeded'.")


def _evenly_pick_k(items: List[ProblemMeta], k: int) -> List[ProblemMeta]:
    """Deterministically pick `k` evenly-spaced items from a sorted list."""
    n = len(items)
    if k <= 0 or n <= 0:
        return []
    if k >= n:
        return list(items)
    picked_idx: List[int] = []
    for i in range(n):
        if int(math.floor((i + 1) * k / n)) > int(math.floor(i * k / n)):
            picked_idx.append(i)
    while len(picked_idx) < k:
        for i in range(n):
            if i not in picked_idx:
                picked_idx.append(i)
                break
    return [items[i] for i in sorted(picked_idx[:k])]


def _build_core50_ids(catalog: Dict[int, List[ProblemMeta]]) -> Dict[int, List[int]]:
    """Build nested 50-task core set (L1:20, L2:20, L3:10) containing all rep35 + probe12 tasks."""
    result: Dict[int, List[int]] = {}
    for lvl, probs in catalog.items():
        selected = set(OFFICIAL_REP35_IDS.get(lvl, [])) | set(ONLINE_PROBE12_IDS.get(lvl, []))
        for fam, extra_total in CORE50_ADDITIONS_FROM_REP35.get(lvl, {}).items():
            rep_fam_count = sum(
                1 for p in probs if p.family == fam and p.problem_id in OFFICIAL_REP35_IDS.get(lvl, [])
            )
            target_fam_count = rep_fam_count + extra_total
            already_fam_count = sum(1 for p in probs if p.family == fam and p.problem_id in selected)
            need = max(0, target_fam_count - already_fam_count)
            if need > 0:
                candidates = sorted(
                    [p for p in probs if p.family == fam and p.problem_id not in selected],
                    key=lambda x: x.problem_id,
                )
                for picked in _evenly_pick_k(candidates, need):
                    selected.add(picked.problem_id)
        result[lvl] = sorted(selected)
    return result


def _build_core100_ids(catalog: Dict[int, List[ProblemMeta]]) -> Dict[int, List[int]]:
    """Build nested 100-task core set (L1:40, L2:40, L3:20) strictly containing core50."""
    core50_ids = _build_core50_ids(catalog)
    result: Dict[int, List[int]] = {}
    for lvl, probs in catalog.items():
        selected = set(core50_ids.get(lvl, []))
        for fam, target_count in CORE100_FAMILY_TARGETS.get(lvl, {}).items():
            already = sum(1 for p in probs if p.family == fam and p.problem_id in selected)
            need = max(0, target_count - already)
            if need > 0:
                candidates = sorted(
                    [p for p in probs if p.family == fam and p.problem_id not in selected],
                    key=lambda x: x.problem_id,
                )
                for picked in _evenly_pick_k(candidates, need):
                    selected.add(picked.problem_id)
        result[lvl] = sorted(selected)
    return result


def generate_split_spec(
    catalog: Dict[int, List[ProblemMeta]],
    split_mode: str = "full_no_split",
    base_pool: str = "full",
    train_ratio: float = 0.5,
    sampling: str = "deterministic",
    seed: int = 42,
    levels: Tuple[int, ...] = (1, 2, 3),
    custom_json_path: Optional[Path] = None,
) -> Dict[str, object]:
    """
    Produce a structured split specification dictionary.

    Supported `split_mode`:
      1. `full_no_split`:
         All 250 problems per level (`level1`, `level2`, `level3`), no train/test partition.
      2. `rep35_no_split`:
         Official 35 representative problems per level (`level1-rep`, `level2-rep`, `level3-rep`), no train/test partition.
      3. `rep35_train_rest_test`:
         Official 35 representative problems as `train`, remaining 215 problems as `test` (per level).
      4. `stratified`:
         Operator-family stratified split on `base_pool` (`full` or `rep35`) with `train_ratio` and `sampling` (`deterministic` or `seeded`).
      5. `custom_json`:
         Load explicit problem IDs per level from `custom_json_path`.
    """
    if custom_json_path is not None or split_mode == "custom_json":
        if custom_json_path is None:
            raise ValueError("--custom-split path is required when split_mode='custom_json'")
        raw = json.loads(Path(custom_json_path).read_text(encoding="utf-8"))
        # If raw is already a full spec generated by split_manager, return it directly
        if "benchmarks" in raw:
            return raw
        # Otherwise build from simple ID map: {"level1": {"train": [...], "test": [...]} or {"all": [...]}}
        benchmarks: Dict[str, List[Dict[str, object]]] = {}
        for lvl in levels:
            lvl_key = f"level{lvl}"
            if lvl_key not in raw:
                continue
            by_id = {p.problem_id: p for p in catalog.get(lvl, [])}
            entry = raw[lvl_key]
            if isinstance(entry, list):
                benchmarks[f"level{lvl}-custom"] = [asdict(by_id[pid]) for pid in entry if pid in by_id]
            elif isinstance(entry, dict):
                for part_name, pid_list in entry.items():
                    benchmarks[f"level{lvl}-{part_name}"] = [
                        asdict(by_id[pid]) for pid in pid_list if pid in by_id
                    ]
        return {
            "split_mode": "custom_json",
            "source_file": str(custom_json_path),
            "regime": "custom",
            "benchmarks": benchmarks,
        }

    benchmarks = {}
    no_split_modes = ("full_no_split", "rep35_no_split", "probe12_no_split", "core50_no_split", "core100_no_split")
    regime = "no_split" if split_mode in no_split_modes else "train_test"
    core50_ids = _build_core50_ids(catalog) if split_mode == "core50_no_split" else {}
    core100_ids = _build_core100_ids(catalog) if split_mode == "core100_no_split" else {}

    for lvl in levels:
        probs = catalog.get(lvl, [])
        if not probs:
            continue

        if split_mode == "full_no_split":
            benchmarks[f"level{lvl}"] = [asdict(p) for p in probs]

        elif split_mode == "rep35_no_split":
            rep_probs = [p for p in probs if p.in_official_rep35]
            benchmarks[f"level{lvl}-rep"] = [asdict(p) for p in rep_probs]

        elif split_mode == "probe12_no_split":
            probe_set = set(ONLINE_PROBE12_IDS.get(lvl, []))
            benchmarks[f"level{lvl}-probe12"] = [asdict(p) for p in probs if p.problem_id in probe_set]

        elif split_mode == "core50_no_split":
            c50_set = set(core50_ids.get(lvl, []))
            benchmarks[f"level{lvl}-core50"] = [asdict(p) for p in probs if p.problem_id in c50_set]

        elif split_mode == "core100_no_split":
            c100_set = set(core100_ids.get(lvl, []))
            benchmarks[f"level{lvl}-core100"] = [asdict(p) for p in probs if p.problem_id in c100_set]

        elif split_mode == "rep35_train_rest_test":
            train_probs = [p for p in probs if p.in_official_rep35]
            test_probs = [p for p in probs if not p.in_official_rep35]
            benchmarks[f"level{lvl}-train"] = [asdict(p) for p in train_probs]
            benchmarks[f"level{lvl}-test"] = [asdict(p) for p in test_probs]

        elif split_mode == "stratified":
            pool = [p for p in probs if p.in_official_rep35] if base_pool == "rep35" else list(probs)
            # Group by family preserving family order, then flatten in family-clustered order
            # and apply stratified stride across the family-ordered list so both family balance
            # and exact total ratio round(len(pool) * train_ratio) are strictly preserved.
            families: Dict[str, List[ProblemMeta]] = {}
            for p in pool:
                families.setdefault(p.family, []).append(p)

            rng = random.Random(seed + lvl * 1000)
            family_ordered_pool: List[ProblemMeta] = []
            for fam, fam_probs in families.items():
                fam_probs_sorted = sorted(fam_probs, key=lambda x: x.problem_id)
                if sampling == "seeded":
                    rng.shuffle(fam_probs_sorted)
                family_ordered_pool.extend(fam_probs_sorted)

            # Use deterministic even-spacing across the family-grouped sequence
            # (for 'seeded', each family's internal order was already shuffled with `seed`)
            tr_idx, te_idx = _select_stratum_indices(
                len(family_ordered_pool),
                train_ratio=train_ratio,
                sampling="deterministic",
                rng=rng,
            )
            train_list = sorted([family_ordered_pool[i] for i in tr_idx], key=lambda x: x.problem_id)
            test_list = sorted([family_ordered_pool[i] for i in te_idx], key=lambda x: x.problem_id)
            suffix = "-rep" if base_pool == "rep35" else ""
            benchmarks[f"level{lvl}{suffix}-train"] = [asdict(p) for p in train_list]
            benchmarks[f"level{lvl}{suffix}-test"] = [asdict(p) for p in test_list]
        else:
            raise ValueError(
                f"Unknown split_mode '{split_mode}'. Supported: "
                "full_no_split, rep35_no_split, probe12_no_split, core50_no_split, core100_no_split, "
                "rep35_train_rest_test, stratified, custom_json"
            )

    summary_counts = {k: len(v) for k, v in benchmarks.items()}
    return {
        "split_mode": split_mode,
        "regime": regime,
        "base_pool": base_pool,
        "train_ratio": train_ratio if split_mode == "stratified" else None,
        "sampling": sampling if split_mode == "stratified" else None,
        "seed": seed if (split_mode == "stratified" and sampling == "seeded") else None,
        "levels": list(levels),
        "summary_counts": summary_counts,
        "benchmarks": benchmarks,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="KernelBench Flexible Split Manager")
    parser.add_argument(
        "--kernelbench-repo",
        default="../KernelBench",
        help="Path to upstream ScalingIntelligence/KernelBench repository",
    )
    parser.add_argument(
        "--split-mode",
        choices=[
            "full_no_split",
            "rep35_no_split",
            "probe12_no_split",
            "core50_no_split",
            "core100_no_split",
            "rep35_train_rest_test",
            "stratified",
            "custom_json",
            "export_all_presets",
        ],
        default="export_all_presets",
        help="Split strategy to generate",
    )
    parser.add_argument(
        "--base-pool",
        choices=["full", "rep35"],
        default="full",
        help="Base problem pool when --split-mode=stratified ('full' = 250 problems, 'rep35' = 35 representative problems)",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.5,
        help="Train ratio in (0, 1) within each operator family when --split-mode=stratified (e.g., 0.2, 0.5, 0.8)",
    )
    parser.add_argument(
        "--sampling",
        choices=["deterministic", "seeded"],
        default="deterministic",
        help="'deterministic' (default, fixed even stride with zero randomness) or 'seeded' (reproducible random draw with --seed)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed when --sampling=seeded")
    parser.add_argument("--levels", default="1,2,3", help="Comma-separated levels to include (default: 1,2,3)")
    parser.add_argument("--custom-split", default=None, help="Path to custom split JSON when --split-mode=custom_json")
    parser.add_argument("--output-dir", default="splits", help="Directory to write split manifest JSON files")
    args = parser.parse_args()

    levels = tuple(int(x.strip()) for x in args.levels.split(",") if x.strip())
    kb_repo = Path(args.kernelbench_repo)
    catalog = discover_catalog(kb_repo, levels=levels)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.split_mode == "export_all_presets":
        presets = [
            ("full_no_split.json", dict(split_mode="full_no_split")),
            ("rep35_no_split.json", dict(split_mode="rep35_no_split")),
            ("probe12_no_split.json", dict(split_mode="probe12_no_split")),
            ("core50_no_split.json", dict(split_mode="core50_no_split")),
            ("core100_no_split.json", dict(split_mode="core100_no_split")),
            ("rep35_train_rest_test.json", dict(split_mode="rep35_train_rest_test")),
            ("stratified_full_50_50_det.json", dict(split_mode="stratified", base_pool="full", train_ratio=0.5, sampling="deterministic")),
            ("stratified_full_20_80_det.json", dict(split_mode="stratified", base_pool="full", train_ratio=0.2, sampling="deterministic")),
            ("stratified_full_80_20_det.json", dict(split_mode="stratified", base_pool="full", train_ratio=0.8, sampling="deterministic")),
            ("stratified_rep35_50_50_det.json", dict(split_mode="stratified", base_pool="rep35", train_ratio=0.5, sampling="deterministic")),
        ]
        for fname, kwargs in presets:
            spec = generate_split_spec(catalog, levels=levels, **kwargs)
            dest = out_dir / fname
            dest.write_text(json.dumps(spec, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"[split_manager] Wrote {dest}: {spec['summary_counts']}")
        return 0

    spec = generate_split_spec(
        catalog,
        split_mode=args.split_mode,
        base_pool=args.base_pool,
        train_ratio=args.train_ratio,
        sampling=args.sampling,
        seed=args.seed,
        levels=levels,
        custom_json_path=Path(args.custom_split) if args.custom_split else None,
    )
    out_file = out_dir / f"{args.split_mode}.json"
    out_file.write_text(json.dumps(spec, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[split_manager] Wrote {out_file}: {spec['summary_counts']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
