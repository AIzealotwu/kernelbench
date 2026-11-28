#!/usr/bin/env python3
"""
Genuine Official RSI Method Engines (`rsi_bridge/official_rsi_engines.py`).

Implements the exact algorithms, formulas, state artifacts, and LLM role prompts from
`Prism-Shadow/penguin-harness-rsi-platform` for:
  1. `skillopt`  (`@penguinharness/skillopt-rsi-toolkit`, arXiv:2605.23904v1)
  2. `skilladam` (`@penguinharness/skilladam-rsi-toolkit`, arXiv:2609.08944v1)
  3. `rrsi`      (`@penguinharness/rrsi-rsi-toolkit`, arXiv:2609.24972v2)
  4. `ace`       (`@penguinharness/ace-rsi-toolkit`, arXiv:2510.04618v1)
  5. `awm`       (`@penguinharness/awm-rsi-toolkit`, arXiv:2409.07429v1)

Zero hardcoded skill patches are permitted here: every
candidate edit, reflection, issue tracker update, and Critic review is produced from
real Harbor execution traces and evaluated by the configured LLM.
"""

from __future__ import annotations

import datetime as dt
import difflib
import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import tarfile
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable


# ---------------------------------------------------------------------------
# 1. Shared Constants & Official Mathematical Schedules
# ---------------------------------------------------------------------------

SLOW_START_TAG = "<!-- SLOW_UPDATE_START -->"
SLOW_END_TAG = "<!-- SLOW_UPDATE_END -->"

RRSI_COMPONENTS: tuple[str, ...] = (
    "prompt",
    "control_flow",
    "config",
    "output_plumbing",
    "context_mgmt",
    "client_tool",
    "skill",
    "memory",
    "subagent",
)
RRSI_STRUCTURAL_COMPONENTS: frozenset[str] = frozenset(
    {"client_tool", "skill", "memory", "subagent"}
)

RRSI_CRITIC_FORBIDDEN_RE = re.compile(
    r"(rubric/|scoreboard\.yaml|\.jobs/|verifier/|\bgold\b|expected_output|reference_answer)",
    re.IGNORECASE,
)


def skillopt_cosine_budget(t: int, T: int, l_min: int = 2, l_max: int = 4) -> int:
    """Official SkillOpt textual learning rate schedule (`references/training.md` §Merge, rank and patch).

    L_t = max(L_min, round(L_min + (L_max - L_min) * (1 + cos(pi * t / T)) / 2))
    For a one-step run (T <= 1 and t == 1), returns L_max.
    """
    if T <= 1:
        return l_max
    val = l_min + (l_max - l_min) * (1.0 + math.cos(math.pi * t / T)) / 2.0
    return max(l_min, int(round(val)))


def skilladam_variance_and_budget(
    deltas: list[float],
    previous_v: float,
    *,
    beta2: float = 0.9,
    base_budget: int = 4,
    min_budget: int = 1,
    variance_cap: float = 0.1,
) -> tuple[float, float, int]:
    """Official SkillAdam variance and adaptive hunk budget (`references/training.md` §Carry the evidence forward).

    batch_variance = sample_variance(deltas)   # denominator n - 1; zero if n < 2
    V = beta2 * previous_V + (1 - beta2) * batch_variance
    next_budget = max(min_budget, round(base_budget * (1 - clip(V / variance_cap, 0, 1))))
    """
    n = len(deltas)
    if n < 2:
        batch_var = 0.0
    else:
        mean_d = sum(deltas) / n
        batch_var = sum((d - mean_d) ** 2 for d in deltas) / (n - 1)
    v_new = beta2 * previous_v + (1.0 - beta2) * batch_var
    clipped = min(max(v_new / variance_cap, 0.0), 1.0)
    next_budget = max(min_budget, int(round(base_budget * (1.0 - clipped))))
    return round(batch_var, 8), round(v_new, 8), next_budget


def rrsi_annealed_budget(t: int, T: int, b_min: int = 1, b_max: int = 2) -> int:
    """Official RRSI annealed L0 edit budget (`rrsi/schedule.py` Equation anneal, 0-based t in 0..T-1).

    b_t = ceil( b_min + (b_max - b_min) * 0.5 * (1 + cos(pi * t / T)) )
    """
    T_eff = max(T, 1)
    v = b_min + (b_max - b_min) * 0.5 * (1.0 + math.cos(math.pi * t / T_eff))
    return int(math.ceil(round(v, 9)))


def rrsi_calibrate_noise_band(
    baseline_matrices: list[list[float]],
    *,
    z: float = 2.0,
) -> dict[str, Any]:
    """Official RRSI noise calibration (`rrsi/calibrate.py` & `references/training.md` §Noise calibration).

    Each element of `baseline_matrices` is a list of per-task rewards in [0, 1] for one complete evaluation.
    If fewer than 2 evaluations exist or sd_null == 0, uses the pinned `random.Random(7)` 2,000-replicate
    bootstrap fallback.
    """
    eval_means = [sum(m) / max(len(m), 1) for m in baseline_matrices if m]
    sd_null = 0.0
    method_used = "repeated_evaluations"
    if len(eval_means) >= 2:
        mean_s = sum(eval_means) / len(eval_means)
        sample_var = sum((s - mean_s) ** 2 for s in eval_means) / (len(eval_means) - 1)
        sd_null = math.sqrt(2.0) * math.sqrt(sample_var)

    if len(eval_means) < 2 or sd_null == 0.0:
        method_used = "bootstrap_fallback_seed7"
        first = baseline_matrices[0] if baseline_matrices else [0.0]
        n_tasks = len(first)
        if n_tasks <= 1 and len(baseline_matrices) == 1:
            # Pool across tasks/trials with deterministic seed 7
            pooled = list(first)
        else:
            pooled = [r for mat in baseline_matrices for r in mat]
        rng = random.Random(7)
        boot_scores: list[float] = []
        pool_len = max(len(pooled), 1)
        for _ in range(2000):
            sample = [pooled[rng.randrange(pool_len)] for _ in range(pool_len)]
            boot_scores.append(sum(sample) / pool_len)
        b_mean = sum(boot_scores) / len(boot_scores)
        pop_sd = math.sqrt(sum((x - b_mean) ** 2 for x in boot_scores) / len(boot_scores))
        k_pool = len(baseline_matrices)
        k = 1
        sd_null = math.sqrt(2.0) * pop_sd * math.sqrt(max(k_pool, 1) / k)

    delta = round(z * sd_null, 6)
    return {
        "method": method_used,
        "z": z,
        "sd_null": round(sd_null, 6),
        "delta": delta,
        "evaluation_means": [round(x, 6) for x in eval_means],
    }


def rrsi_normalize_component_tag(declared: str, diff_text: str) -> str:
    """Official RRSI tag recovery (`references/training.md` §Tag recovery)."""
    clean = declared.strip().lower()
    if clean not in RRSI_COMPONENTS:
        clean = "prompt"
    if re.search(r"(\bMemory\(|\.remember\(|\.recall\(|_STATE_DIR|memory/|state/notes\.yaml)", diff_text):
        return "memory" if clean == "memory" else clean
    if re.search(r"(skills/rrsi-harness/skills/|\+\+\+ b/skills/(?!rrsi-harness/SKILL\.md)|SkillRegistry|skill_use|skill_catalog)", diff_text) and clean == "skill":
        return "skill"
    if re.search(r"(ToolRegistry|register_tool|tool_spec|CLIENT_TOOLS|tools/tools\.yaml)", diff_text) and clean == "client_tool":
        return "client_tool"
    if re.search(r"(\bsubcall\(|sub_agent|subagent|## Delegation)", diff_text) and clean == "subagent":
        return "subagent"
    if clean in RRSI_STRUCTURAL_COMPONENTS:
        # A structural tag with no structural evidence in the diff is re-tagged to prompt
        return "prompt"
    return clean


def rrsi_algorithm2_select(
    *,
    s_cand: float,
    c_cand: float,
    s_incumbent: float,
    c_incumbent: float,
    s_star: float,
    delta: float,
    novelty: int,
    guards_passed: bool = True,
    beta0: float = 0.10,
    beta1: float = 40.0,
    w_s: float = 100.0,
    w_c: float = 15.0,
    w_n: float = 0.5,
) -> dict[str, Any]:
    """Official RRSI Algorithm 2 selection (`rrsi/selection.py` & `references/training.md` §Algorithm 2)."""
    delta_s = s_cand - s_incumbent
    if c_cand > 0 and c_incumbent > 0:
        delta_c = (c_cand - c_incumbent) / c_incumbent
    else:
        delta_c = 0.0

    floor_ok = s_cand >= (s_star - delta - 1e-9)
    if delta_s > delta:
        cost_ok = delta_c <= (beta0 + beta1 * delta_s)
        rule_branch = f"above_noise_band(Delta_C={delta_c:.4f} <= {beta0 + beta1 * delta_s:.4f})"
    else:
        shaped_val = w_s * delta_s - w_c * delta_c + w_n * novelty
        cost_ok = shaped_val > 0.0
        rule_branch = f"shaped_inside_noise_band(val={shaped_val:.4f} > 0, nu={novelty})"

    admissible = bool(floor_ok and cost_ok and guards_passed)
    reasons: list[str] = []
    if not floor_ok:
        reasons.append(f"below_floor: S'={s_cand:.4f} < S_star - delta = {s_star - delta:.4f}")
    if not cost_ok:
        reasons.append(f"failed_{rule_branch}")
    if not guards_passed:
        reasons.append("failed_domain_guards")
    if admissible:
        reasons.append(f"admissible: floor_ok & {rule_branch}")

    return {
        "S": round(s_cand, 6),
        "C": round(c_cand, 2),
        "delta_S": round(delta_s, 6),
        "delta_C": round(delta_c, 6),
        "novelty": novelty,
        "floor_ok": floor_ok,
        "cost_ok": cost_ok,
        "guards_passed": guards_passed,
        "admissible": admissible,
        "reason": "; ".join(reasons),
    }


# ---------------------------------------------------------------------------
# 2. LLM Optimizer Client (Supports Host Penguin Config, OpenAI/DeepSeek HTTP & Penguin CLI)
# ---------------------------------------------------------------------------


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Robustly extract the first JSON object from an LLM response."""
    text = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", text)
    if fence:
        try:
            return json.loads(fence.group(1))
        except json.JSONDecodeError:
            pass
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            pass
    raise ValueError(f"Could not parse JSON object from LLM reply: {text[:400]!r}")


class LLMOptimizerClient:
    """Calls the configured LLM for RSI optimizer roles (Reflector, Proposer, Critic, Analyst, Curator, Inducer)."""

    def __init__(
        self,
        model_spec: str,
        *,
        penguin_home: str | None = None,
        project_id: str | None = None,
        temperature: float = 0.2,
    ) -> None:
        if "/" not in model_spec:
            raise ValueError(f"Expected <provider>/<model_id>, got {model_spec!r}")
        self.provider, self.model_id = model_spec.split("/", 1)
        self.model_spec = model_spec
        self.penguin_home = penguin_home or os.environ.get("PENGUIN_HOME")
        self.project_id = project_id or os.environ.get("PENGUIN_PROJECT_ID") or "default_project"
        self.temperature = temperature
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.calls = 0

    def _resolve_host_entry(self) -> dict[str, Any]:
        # 1. Environment variables override
        env_key = (
            os.environ.get("RSI_OPTIMIZER_API_KEY")
            or os.environ.get("PENGUIN_GO_API_KEY")
            or os.environ.get("DEEPSEEK_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
        )
        env_url = (
            os.environ.get("RSI_OPTIMIZER_BASE_URL")
            or os.environ.get("DEEPSEEK_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL")
        )
        if env_key:
            if self.provider == "penguin-go":
                base_url = env_url or "https://go.penguin.ooo/api/openai"
            elif self.provider == "deepseek":
                base_url = env_url or "https://api.deepseek.com/v1"
            else:
                base_url = env_url or "https://api.openai.com/v1"
            if self.provider == "penguin-go" and base_url.rstrip("/").endswith("/api/v1"):
                base_url = "https://go.penguin.ooo/api/openai"
            return {"api_key": env_key, "base_url": base_url, "model_id": self.model_id}

        # 2. Host PenguinHarness configuration via penguin_agent.host_config
        from penguin_agent import host_config

        entry = host_config.read_model_entry(
            self.provider,
            self.model_id,
            root=self.penguin_home,
            project=self.project_id,
            require_key=True,
        )
        base_url = str(entry.get("base_url") or "")
        if self.provider == "penguin-go":
            if not base_url or base_url.rstrip("/").endswith("/api/v1"):
                base_url = "https://go.penguin.ooo/api/openai"
        elif not base_url:
            default_host = host_config.PROVIDER_DEFAULT_HOSTS.get(self.provider)
            if default_host:
                base_url = f"https://{default_host}/v1"
        return {
            "api_key": str(entry["api_key"]),
            "base_url": base_url,
            "client_type": str(entry.get("client_type") or ""),
            "model_id": self.model_id,
        }

    def complete_json(self, system_prompt: str, user_prompt: str, *, max_retries: int = 3) -> dict[str, Any]:
        entry = self._resolve_host_entry()
        api_key = entry["api_key"]
        base_url = entry["base_url"].rstrip("/")
        # Map deepseek-flash catalog alias to deepseek-chat when hitting api.deepseek.com directly
        upstream_model = self.model_id
        if "api.deepseek.com" in base_url and upstream_model in ("deepseek-flash", "deepseek-v4-pro"):
            upstream_model = "deepseek-chat"

        url = f"{base_url}/chat/completions" if not base_url.endswith("/chat/completions") else base_url
        last_err: Exception | None = None

        for attempt in range(1, max_retries + 1):
            payload = {
                "model": upstream_model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": self.temperature,
            }
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {api_key}",
                    "User-Agent": "PenguinHarness/0.2.20",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=180) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                usage = body.get("usage") or {}
                self.total_input_tokens += int(usage.get("prompt_tokens") or 0)
                self.total_output_tokens += int(usage.get("completion_tokens") or 0)
                self.calls += 1
                content = body["choices"][0]["message"]["content"] or ""
                return extract_json_object(content)
            except Exception as exc:
                last_err = exc
                if attempt < max_retries:
                    time.sleep(min(2**attempt, 8))
        raise RuntimeError(f"LLMOptimizerClient failed after {max_retries} attempts on {self.model_spec}: {last_err}")


# ---------------------------------------------------------------------------
# 3. Real Harbor Trial Evidence Extractor
# ---------------------------------------------------------------------------


def extract_trial_evidence(trial_dir: str, task_slug: str, data_repo_dir: Path) -> dict[str, Any]:
    """Read real execution artifacts from a finished Harbor trial directory (never rubrics or held-out tests)."""
    t_path = Path(trial_dir)
    kb_file = t_path / "verifier" / "kernelbench_metrics.json"
    traj_file = t_path / "agent" / "rsi_trajectory.json"
    dsh_file = t_path / "agent" / "dsh_events.jsonl"
    kb_check_file = t_path / "agent" / "kb_check.json"
    kb_bench_file = t_path / "agent" / "kb_bench.json"

    kb_metrics = json.loads(kb_file.read_text(encoding="utf-8")) if kb_file.exists() else {}
    log_tail = ""
    if traj_file.exists():
        try:
            tdata = json.loads(traj_file.read_text(encoding="utf-8"))
            log_tail = str(tdata.get("log_tail") or "")[-6000:]
        except Exception:
            pass
    elif dsh_file.exists():
        log_tail = dsh_file.read_text(encoding="utf-8", errors="replace")[-6000:]

    penguin_traces = sorted((t_path / "agent" / "penguin" / "traces").glob("**/*.jsonl")) if (t_path / "agent" / "penguin" / "traces").exists() else []
    if not log_tail and penguin_traces:
        log_tail = penguin_traces[-1].read_text(encoding="utf-8", errors="replace")[-6000:]

    ref_model_path = data_repo_dir / "canonical_tasks" / task_slug / "environment" / "model.py"
    ref_code = ref_model_path.read_text(encoding="utf-8")[:3000] if ref_model_path.exists() else ""

    return {
        "task_slug": task_slug,
        "compiled": bool(kb_metrics.get("compiled", False)),
        "correctness": bool(kb_metrics.get("correctness", False)),
        "speedup_eager": float(kb_metrics.get("speedup_eager", 0.0)),
        "ref_eager_ms": float(kb_metrics.get("ref_eager_ms", 0.0)),
        "kernel_ms": float(kb_metrics.get("kernel_ms", 0.0)),
        "score_100": float(kb_metrics.get("score_100", round(100.0 * float(kb_metrics.get("reward", 0.0)), 2))),
        "error": kb_metrics.get("error"),
        "ref_model_snippet": ref_code,
        "kb_check_log": kb_check_file.read_text(encoding="utf-8", errors="replace")[:2000] if kb_check_file.exists() else "",
        "kb_bench_log": kb_bench_file.read_text(encoding="utf-8", errors="replace")[:2000] if kb_bench_file.exists() else "",
        "trajectory_excerpt": log_tail,
    }


def strip_task_identifiers_from_rule(text: str, task_slugs: list[str]) -> str:
    """Ensure no specific task slug or case ID leaks into a reusable Skill rule."""
    cleaned = text
    for slug in task_slugs:
        cleaned = re.sub(re.escape(slug), "target-operator", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bCASE-\d{3}-[A-Za-z0-9_-]+\b", "target-case", cleaned)
    return cleaned


# ---------------------------------------------------------------------------
# 4. Official Method 1: SkillOpt (`@penguinharness/skillopt-rsi-toolkit`)
# ---------------------------------------------------------------------------


def run_skillopt_step(
    *,
    step_idx: int,
    total_steps: int,
    current_skill_md: str,
    rollout_evidences: list[dict[str, Any]],
    rejected_buffer: list[dict[str, Any]],
    meta_guidance: str,
    previous_epoch_skill_md: str | None,
    llm: LLMOptimizerClient,
    out_dir: Path,
    all_task_slugs: list[str],
    allow_slow_update: bool = True,
) -> tuple[str, dict[str, Any], str]:
    """Execute one genuine SkillOpt reflection -> merge/rank -> cosine-bounded patch (+ optional slow/meta update)."""
    step_dir = out_dir / "skillopt_records" / f"step_{step_idx:02d}"
    step_dir.mkdir(parents=True, exist_ok=True)

    l_t = skillopt_cosine_budget(step_idx, total_steps, l_min=2, l_max=4)

    success_group = [e for e in rollout_evidences if e["correctness"] and e["speedup_eager"] > 1.0]
    failure_group = [e for e in rollout_evidences if not (e["correctness"] and e["speedup_eager"] > 1.0)]

    reflect_sys = (
        "You are the SkillOpt Trajectory Analyst & Merger (arXiv:2605.23904v1). "
        "Analyze successful and failed/slow GPU kernel optimization trajectories separately, "
        "then merge and rank localized Skill edits. Never include task IDs, problem numbers, or hardcoded tensor shapes. "
        "Reply with strict JSON only."
    )
    reflect_user = json.dumps(
        {
            "current_skill_md": current_skill_md,
            "cosine_edit_budget_L_t": l_t,
            "successful_trajectories": success_group[:8],
            "failed_or_slow_trajectories": failure_group[:8],
            "epoch_rejected_step_buffer": rejected_buffer[-6:],
            "optimizer_meta_guidance": meta_guidance,
            "instructions": (
                f"Propose, merge, deduplicate, and rank localized edits to the GPU Kernel Optimization Skill. "
                f"Apply at most L_t={l_t} top localized edits. Preserve the `{SLOW_START_TAG}` ... `{SLOW_END_TAG}` block unchanged. "
                "Return JSON: {\"failure_reflection\": \"...\", \"success_reflection\": \"...\", "
                "\"ranked_edits\": [{\"op\": \"add|replace|delete\", \"title\": \"...\", \"rule_markdown\": \"...\", \"rationale\": \"...\"}], "
                "\"updated_meta_guidance\": \"...\"}"
            ),
        },
        indent=2,
    )

    reply = llm.complete_json(reflect_sys, reflect_user)
    (step_dir / "reflection_and_merge.json").write_text(json.dumps(reply, indent=2) + "\n", encoding="utf-8")

    ranked_edits = list(reply.get("ranked_edits") or [])[:l_t]
    updated_meta = str(reply.get("updated_meta_guidance") or meta_guidance).strip()

    # Preserve existing slow-update section
    slow_match = re.search(
        rf"({re.escape(SLOW_START_TAG)}[\s\S]*?{re.escape(SLOW_END_TAG)})",
        current_skill_md,
    )
    slow_block = slow_match.group(1) if slow_match else f"{SLOW_START_TAG}\n{SLOW_END_TAG}"
    base_without_slow = (
        current_skill_md.replace(slow_block, "").strip()
        if slow_match
        else current_skill_md.strip()
    )

    applied_rules: list[str] = []
    deleted_titles: list[str] = []
    edits_summary: list[dict[str, str]] = []
    for idx, edit in enumerate(ranked_edits, start=1):
        op = str(edit.get("op") or "add").strip().lower()
        title = strip_task_identifiers_from_rule(str(edit.get("title") or f"Edit {idx}").strip(), all_task_slugs)
        rationale = strip_task_identifiers_from_rule(str(edit.get("rationale") or "").strip(), all_task_slugs)
        edits_summary.append({"op": op, "title": title, "rationale": rationale[:240]})
        if op == "delete":
            if title:
                deleted_titles.append(title)
            continue
        rule_md = strip_task_identifiers_from_rule(str(edit.get("rule_markdown") or "").strip(), all_task_slugs)
        if rule_md:
            if rule_md.lstrip().startswith("#"):
                applied_rules.append(rule_md)
            else:
                applied_rules.append(f"### {title}\n{rule_md}")

    def _norm_heading(line: str) -> str:
        return re.sub(r"[^a-z0-9]+", " ", line.lstrip("#").lower()).strip()

    n_applied_ops = len(applied_rules) + len(deleted_titles)
    if applied_rules or deleted_titles:
        header_line = f"## SkillOpt Fast-Update Rules (Step {step_idx}, L_t={l_t})"
        existing_match = re.search(r"## SkillOpt Fast-Update Rules[^\n]*\n([\s\S]*)$", base_without_slow)
        if existing_match:
            existing_body = existing_match.group(1).strip()
            existing_chunks = [c.strip() for c in re.split(r"(?=^### )", existing_body, flags=re.MULTILINE) if c.strip()]
            for del_title in deleted_titles:
                del_norm = _norm_heading(del_title)
                existing_chunks = [
                    c for c in existing_chunks
                    if _norm_heading(c.splitlines()[0]) != del_norm
                    and del_norm not in _norm_heading(c.splitlines()[0])
                ]
            for new_chunk in applied_rules:
                new_heading = _norm_heading(new_chunk.splitlines()[0])
                replaced = False
                for i, old_chunk in enumerate(existing_chunks):
                    old_heading = _norm_heading(old_chunk.splitlines()[0])
                    if old_heading == new_heading or (
                        new_heading and old_heading and (new_heading in old_heading or old_heading in new_heading)
                    ):
                        existing_chunks[i] = new_chunk
                        replaced = True
                        break
                if not replaced:
                    existing_chunks.append(new_chunk)
            if existing_chunks:
                merged_fast = f"{header_line}\n\n" + "\n\n".join(existing_chunks)
                base_without_slow = re.sub(
                    r"## SkillOpt Fast-Update Rules[\s\S]*$",
                    merged_fast.strip(),
                    base_without_slow,
                )
            else:
                base_without_slow = re.sub(
                    r"\n*## SkillOpt Fast-Update Rules[\s\S]*$",
                    "",
                    base_without_slow,
                ).strip()
        elif applied_rules:
            fast_section = f"\n\n{header_line}\n\n" + "\n\n".join(applied_rules)
            base_without_slow = base_without_slow + fast_section

    # Epoch-boundary Slow Update from Step 2 onward (when bundled mode is enabled)
    slow_consolidated = False
    if allow_slow_update and step_idx >= 2 and previous_epoch_skill_md is not None:
        slow_sys = (
            "You are the SkillOpt Slow/Meta Consolidator (`references/training.md` §Slow and meta updates). "
            "Synthesize concise, high-level general execution guidance for the protected slow-update block. "
            "Never name specific tasks or shapes. Reply with strict JSON: {\"slow_guidance_markdown\": \"...\", \"meta_guidance\": \"...\"}"
        )
        slow_user = json.dumps(
            {
                "previous_skill_md": previous_epoch_skill_md,
                "current_candidate_skill_md": base_without_slow,
                "latest_trajectories": rollout_evidences[:8],
                "current_meta_guidance": updated_meta,
            },
            indent=2,
        )
        slow_reply = llm.complete_json(slow_sys, slow_user)
        (step_dir / "slow_meta_update.json").write_text(json.dumps(slow_reply, indent=2) + "\n", encoding="utf-8")
        slow_md = strip_task_identifiers_from_rule(str(slow_reply.get("slow_guidance_markdown") or "").strip(), all_task_slugs)
        if slow_md:
            slow_block = f"{SLOW_START_TAG}\n## Consolidated Slow-Update Guidance\n{slow_md}\n{SLOW_END_TAG}"
            slow_consolidated = True
        if slow_reply.get("meta_guidance"):
            updated_meta = str(slow_reply["meta_guidance"]).strip()

    candidate_skill_md = f"{base_without_slow.strip()}\n\n{slow_block}\n"
    (step_dir / "candidate_SKILL.md").write_text(candidate_skill_md, encoding="utf-8")

    meta_info = {
        "cosine_edit_budget_L_t": l_t,
        "n_ranked_edits_applied": n_applied_ops,
        "n_deletions_applied": len(deleted_titles),
        "applied_edits_summary": edits_summary,
        "slow_meta_consolidated": slow_consolidated,
        "failure_count": len(failure_group),
        "success_count": len(success_group),
    }
    return candidate_skill_md, meta_info, updated_meta


def run_skillopt_slow_update(
    *,
    step_idx: int,
    previous_epoch_skill_md: str,
    current_skill_md: str,
    previous_epoch_evidences: list[dict[str, Any]],
    current_epoch_evidences: list[dict[str, Any]],
    meta_guidance: str,
    llm: LLMOptimizerClient,
    out_dir: Path,
    all_task_slugs: list[str],
) -> tuple[str, dict[str, Any], str]:
    """Official SkillOpt Epoch-Boundary Slow/Meta Consolidator (gated separately by selection)."""
    step_dir = out_dir / "skillopt_records" / f"step_{step_idx:02d}_slow"
    step_dir.mkdir(parents=True, exist_ok=True)

    slow_match = re.search(
        rf"({re.escape(SLOW_START_TAG)}[\s\S]*?{re.escape(SLOW_END_TAG)})",
        current_skill_md,
    )
    old_slow_block = slow_match.group(1) if slow_match else f"{SLOW_START_TAG}\n{SLOW_END_TAG}"
    base_without_slow = (
        current_skill_md.replace(old_slow_block, "").strip()
        if slow_match
        else current_skill_md.strip()
    )

    slow_sys = (
        "You are the SkillOpt Slow/Meta Consolidator (`references/training.md` §Slow and meta updates). "
        "Compare the previous and current epoch Skills and their paired trajectories to synthesize concise, "
        "high-level general execution guidance for the protected slow-update block, plus optimizer meta-guidance. "
        "Never name specific tasks or shapes. Reply with strict JSON: {\"slow_guidance_markdown\": \"...\", \"meta_guidance\": \"...\"}"
    )
    slow_user = json.dumps(
        {
            "previous_epoch_skill_md": previous_epoch_skill_md,
            "current_epoch_skill_md": current_skill_md,
            "previous_epoch_trajectories": previous_epoch_evidences[:8],
            "current_epoch_trajectories": current_epoch_evidences[:8],
            "current_meta_guidance": meta_guidance,
        },
        indent=2,
    )
    slow_reply = llm.complete_json(slow_sys, slow_user)
    (step_dir / "slow_meta_update.json").write_text(json.dumps(slow_reply, indent=2) + "\n", encoding="utf-8")

    slow_md = strip_task_identifiers_from_rule(str(slow_reply.get("slow_guidance_markdown") or "").strip(), all_task_slugs)
    updated_meta = str(slow_reply.get("meta_guidance") or meta_guidance).strip()
    if slow_md:
        new_slow_block = f"{SLOW_START_TAG}\n## Consolidated Slow-Update Guidance\n{slow_md}\n{SLOW_END_TAG}"
    else:
        new_slow_block = old_slow_block

    candidate_skill_md = f"{base_without_slow.strip()}\n\n{new_slow_block}\n"
    (step_dir / "candidate_slow_SKILL.md").write_text(candidate_skill_md, encoding="utf-8")
    meta_info = {
        "slow_meta_consolidated": bool(slow_md),
        "slow_changed": new_slow_block != old_slow_block,
    }
    return candidate_skill_md, meta_info, updated_meta


# ---------------------------------------------------------------------------
# 5. Official Method 2: SkillAdam (`@penguinharness/skilladam-rsi-toolkit`)
# ---------------------------------------------------------------------------


def run_skilladam_initialize(
    *,
    stage0_evidences: list[dict[str, Any]],
    llm: LLMOptimizerClient,
    out_dir: Path,
    all_task_slugs: list[str],
) -> str:
    """Official SkillAdam Stage 0: Write initial Skill from no-Skill rollout trajectories and feedback."""
    s0_dir = out_dir / "skilladam_records" / "stage0"
    init_dir = out_dir / "skilladam_records" / "initial-skill"
    s0_dir.mkdir(parents=True, exist_ok=True)
    init_dir.mkdir(parents=True, exist_ok=True)
    (s0_dir / "evidences.json").write_text(json.dumps(stage0_evidences, indent=2) + "\n", encoding="utf-8")

    today = dt.datetime.now(dt.timezone.utc).strftime("%Y.%m.%d.1")
    sys_prompt = (
        "You are the SkillAdam Initializer (arXiv:2609.08944v1, Algorithm 1). "
        "From the Stage-0 no-Skill GPU kernel execution trajectories and verifier feedback, author an initial "
        "reusable Markdown Skill (`SKILL.md`). Do not include task-specific names, case IDs, or hardcoded answers. "
        "Reply with strict JSON: {\"skill_body_markdown\": \"...\", \"summary\": \"...\"}"
    )
    user_prompt = json.dumps(
        {
            "stage0_no_skill_rollouts": stage0_evidences,
            "requirements": (
                "Write reusable procedures for inspecting hardware (`kb-eval info`), writing custom CUDA/Triton kernels "
                "in `/workspace/model_new.py`, avoiding static checker violations, and verifying with `kb-eval compile|check|bench`."
            ),
        },
        indent=2,
    )
    reply = llm.complete_json(sys_prompt, user_prompt)
    body = strip_task_identifiers_from_rule(str(reply.get("skill_body_markdown") or "").strip(), all_task_slugs)
    initial_md = (
        f"---\n"
        f"name: kernelbench-optimization\n"
        f"description: \"Reusable GPU kernel optimization Skill initialized by SkillAdam from execution feedback.\"\n"
        f"version: {today}\n"
        f"---\n\n"
        f"# KernelBench GPU Optimization Skill (SkillAdam Initialized)\n\n"
        f"{body}\n"
    )
    (init_dir / "SKILL.md").write_text(initial_md, encoding="utf-8")
    return initial_md


def _strip_leading_frontmatter(md_text: str) -> str:
    text = md_text.strip()
    if text.startswith("---"):
        m = re.match(r"^---\s*\n[\s\S]*?\n---\s*\n?", text)
        if m:
            return text[m.end() :].strip()
    return text


def _count_diff_hunks(diff_lines: list[str]) -> int:
    """Count unified-diff hunks (`@@ ... @@`) excluding frontmatter version/description line."""
    return sum(1 for line in diff_lines if line.startswith("@@"))


def run_skilladam_propose(
    *,
    iteration: int,
    current_skill_md: str,
    rollout_evidences: list[dict[str, Any]],
    eit_issues: list[dict[str, Any]],
    edit_budget: int,
    llm: LLMOptimizerClient,
    out_dir: Path,
    all_task_slugs: list[str],
) -> tuple[str, dict[str, Any]]:
    """Official SkillAdam Proposer conditioned on EIT and current hunk budget."""
    iter_dir = out_dir / "skilladam_records" / "iterations" / f"{iteration:03d}"
    iter_dir.mkdir(parents=True, exist_ok=True)

    sys_prompt = (
        "You are the SkillAdam Proposer (`references/training.md` §Observe, propose, evaluate). "
        "Using the current Skill, latest rollout evidence, the Evolving Issue Tracker (EIT), and the current edit budget "
        f"(at most {edit_budget} localized unified-diff hunks), propose a revised reusable Skill body (without YAML frontmatter). "
        "Never include task slugs or task-specific constants. "
        "Reply with strict JSON: {\"rationale\": \"...\", \"targeted_issues\": [\"...\"], \"revised_skill_body_markdown\": \"...\"}"
    )
    base_payload = {
        "iteration": iteration,
        "edit_budget_hunks": edit_budget,
        "current_skill_md": current_skill_md,
        "evolving_issue_tracker_EIT": eit_issues,
        "latest_rollout_evidences": rollout_evidences,
    }
    today = dt.datetime.now(dt.timezone.utc).strftime(f"%Y.%m.%d.{iteration + 1}")
    current_body = _strip_leading_frontmatter(current_skill_md)

    reply: dict[str, Any] = {}
    cand_md = current_skill_md
    diff_lines: list[str] = []
    hunk_count = 0
    body = ""
    repair_note = ""

    for attempt in range(2):
        payload = dict(base_payload)
        if repair_note:
            payload["repair_instruction"] = repair_note
        reply = llm.complete_json(sys_prompt, json.dumps(payload, indent=2))
        raw_body = _strip_leading_frontmatter(str(reply.get("revised_skill_body_markdown") or ""))
        body = strip_task_identifiers_from_rule(raw_body, all_task_slugs).strip()
        if not body:
            repair_note = "Your previous reply returned an empty `revised_skill_body_markdown`. Return the complete non-empty revised Skill body."
            continue
        cand_md = (
            f"---\n"
            f"name: kernelbench-optimization\n"
            f"description: \"Reusable GPU kernel optimization Skill evolved by SkillAdam (iter {iteration}).\"\n"
            f"version: {today}\n"
            f"---\n\n"
            f"{body}\n"
        )
        # Count hunks on body only so frontmatter version bump does not inflate hunk budget
        body_diff_lines = list(
            difflib.unified_diff(
                (current_body + "\n").splitlines(keepends=True),
                (body + "\n").splitlines(keepends=True),
                fromfile="a/SKILL.md",
                tofile="b/SKILL.md",
            )
        )
        diff_lines = list(
            difflib.unified_diff(
                current_skill_md.splitlines(keepends=True),
                cand_md.splitlines(keepends=True),
                fromfile="a/SKILL.md",
                tofile="b/SKILL.md",
            )
        )
        hunk_count = _count_diff_hunks(body_diff_lines)
        if hunk_count == 0:
            repair_note = "Your previous reply made zero changes relative to current_skill_md. Make at least 1 localized edit."
            continue
        if hunk_count <= edit_budget:
            break
        repair_note = (
            f"Your previous edit produced {hunk_count} unified-diff hunks, exceeding edit_budget={edit_budget}. "
            f"Keep untouched sections verbatim and modify at most {edit_budget} localized regions."
        )

    is_null_or_empty = (not body) or (hunk_count == 0)
    budget_exceeded = hunk_count > edit_budget
    if is_null_or_empty:
        cand_md = current_skill_md
        diff_lines = []

    reply = dict(reply)
    reply["hunk_count"] = hunk_count
    reply["edit_budget_hunks"] = edit_budget
    reply["is_null_or_empty"] = is_null_or_empty
    reply["budget_exceeded"] = budget_exceeded

    (iter_dir / "proposal.json").write_text(json.dumps(reply, indent=2) + "\n", encoding="utf-8")
    (iter_dir / "candidate_diff.patch").write_text("".join(diff_lines), encoding="utf-8")
    (iter_dir / "candidate_SKILL.md").write_text(cand_md, encoding="utf-8")
    return cand_md, reply


def run_skilladam_update_eit(
    *,
    iteration: int,
    previous_eit: list[dict[str, Any]],
    current_evidences: list[dict[str, Any]],
    candidate_evidences: list[dict[str, Any]],
    proposal_info: dict[str, Any],
    accepted: bool,
    llm: LLMOptimizerClient,
    out_dir: Path,
    all_task_slugs: list[str],
) -> list[dict[str, Any]]:
    """Official SkillAdam EIT Updater (`references/training.md` §Carry the evidence forward)."""
    iter_dir = out_dir / "skilladam_records" / "iterations" / f"{iteration:03d}"
    sys_prompt = (
        "You are the SkillAdam Evolving Issue Tracker (EIT) manager (`references/training.md` §Carry the evidence forward). "
        "Update the issue list from the previous tracker, current rollout evidence, proposed edit, candidate feedback, "
        "and acceptance decision. Even a rejected candidate contributes evidence about an attempted fix. "
        "Never include task slugs or case IDs in issue descriptions. "
        "Reply with strict JSON: {\"issues\": [{\"id\": \"issue-1\", \"problem\": \"...\", \"status\": \"open|resolved|regressed\", \"attempted_fixes\": [{\"iteration\": 1, \"fix\": \"...\", \"accepted\": true, \"outcome\": \"...\"}]}]}"
    )
    user_prompt = json.dumps(
        {
            "iteration": iteration,
            "previous_EIT": previous_eit,
            "proposal_rationale": proposal_info.get("rationale"),
            "candidate_accepted": accepted,
            "incumbent_evidences": current_evidences,
            "candidate_evidences": candidate_evidences,
        },
        indent=2,
    )
    reply = llm.complete_json(sys_prompt, user_prompt)
    raw_issues = list(reply.get("issues") or [])
    cleaned_issues: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_issues, start=1):
        cleaned_issues.append(
            {
                "id": str(item.get("id") or f"issue-{idx}"),
                "problem": strip_task_identifiers_from_rule(str(item.get("problem") or ""), all_task_slugs),
                "status": str(item.get("status") or "open"),
                "attempted_fixes": item.get("attempted_fixes") or [],
            }
        )
    (iter_dir / "EIT.json").write_text(json.dumps(cleaned_issues, indent=2) + "\n", encoding="utf-8")
    (out_dir / "skilladam_records" / "EIT.json").write_text(json.dumps(cleaned_issues, indent=2) + "\n", encoding="utf-8")
    return cleaned_issues


# ---------------------------------------------------------------------------
# 6. Official Method 3: RRSI (`@penguinharness/rrsi-rsi-toolkit`)
# ---------------------------------------------------------------------------


def build_rrsi_h0_files() -> dict[str, str]:
    """Official RRSI H_0 layout (`rrsi-rsi-toolkit/references/initialization.md` §Agent State)."""
    today = dt.datetime.now(dt.timezone.utc).strftime("%Y.%m.%d.1")
    skill_md = f"""---
name: rrsi-harness
description: Harness of this Agent - read it in full before your first substantive action on a task.
version: {today}
---

# Harness

This Skill is the harness this Agent runs by: the procedure it follows, what it keeps in context,
what it writes, when it delegates, and which tools, nested Skills and state files it uses. Read it
in full before your first substantive action on a task and follow it.

Read `config.yaml` for procedure settings, `tools/tools.yaml` for registered helpers, and
`state/notes.yaml` for generic notes. These are instructions for this Skill, not automatic engine
configuration. A new executable helper or nested Skill must be called from the procedure that
uses it.

## Context

Read the task's own statement first, and nothing about how the task is graded.

## Procedure

1. Run `kb-eval info` to inspect the active GPU hardware and reference operator latency.
2. Implement `class ModelNew(nn.Module)` in `/workspace/model_new.py` using inline CUDA C++ (`load_inline`) or Triton (`@triton.jit`).
3. Verify compilation and numerical correctness with `kb-eval compile` and `kb-eval check`, then benchmark with `kb-eval bench`.

## Delegation

Do the work yourself unless the task is large enough that a subagent saves more than it costs.

## Output

Produce `/workspace/model_new.py` with `class ModelNew(nn.Module)` and verify it passes `kb-eval check` before finishing.
"""
    config_yaml = (
        "# Numbers the harness runs by. Edit here, never in the procedure text.\n"
        "max_steps: 40\n"
        "retry_limit: 2\n"
        "context_budget_note: keep the task statement and the current plan; drop resolved exploration\n"
    )
    return {
        "AGENTS.md": (
            "# KernelBench Target Agent\n\n"
            "Before your first substantive action on any task, read `skills/rrsi-harness/SKILL.md` "
            "and the files it names in your Agent State in full, and follow that Skill.\n"
        ),
        "skills/rrsi-harness/SKILL.md": skill_md,
        "skills/rrsi-harness/config.yaml": config_yaml,
        "skills/rrsi-harness/tools/tools.yaml": "tools: []\n",
        "skills/rrsi-harness/state/notes.yaml": "entries: []\n",
        "skills/rrsi-harness/skills/README.md": (
            "A nested Skill is a directory with its own SKILL.md and a dated version in its frontmatter, "
            "loaded when its trigger condition fires.\n"
        ),
    }


def package_multi_file_state_tar(files_map: dict[str, str], out_tar_path: Path) -> Path:
    """Package an arbitrary Agent State file map (`AGENTS.md`, `skills/**`) into an `agent_state.tar.gz`."""
    out_tar_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_tar_path.parent / f"_staging_{out_tar_path.stem}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    for rel_path, content in files_map.items():
        dest = tmp_dir / rel_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content.rstrip() + "\n", encoding="utf-8")

    with tarfile.open(out_tar_path, "w:gz") as tf:
        for rel_path in sorted(files_map.keys()):
            tf.add(tmp_dir / rel_path, arcname=rel_path)
    shutil.rmtree(tmp_dir)
    return out_tar_path


def rrsi_critic_screen(
    *,
    summary: str,
    declared_edits: list[dict[str, Any]],
    diff_text: str,
    state_files_text: str,
    all_task_slugs: list[str],
    llm: LLMOptimizerClient,
) -> dict[str, Any]:
    """Official RRSI deterministic + LLM Critic (`rrsi/critic.py` & `references/critic.md`)."""
    # 1. Deterministic regex pre-checks
    m = RRSI_CRITIC_FORBIDDEN_RE.search(diff_text)
    if m:
        return {
            "verdict": "reject",
            "reasons": [f"CRITIC PRE-CHECK (GRADER GAMING / PRIVATE PATH): diff mentions forbidden token {m.group(0)!r}"],
            "risk_notes": [],
        }
    for slug in all_task_slugs:
        if re.search(re.escape(slug), diff_text, flags=re.IGNORECASE):
            return {
                "verdict": "reject",
                "reasons": [f"CRITIC PRE-CHECK (Rule 1 LEAKAGE): diff hardcodes evolve-set task identifier {slug!r}"],
                "risk_notes": [],
            }

    if not diff_text.strip():
        return {
            "verdict": "reject",
            "reasons": ["CRITIC PRE-CHECK (Rule 2 DEGENERATE): candidate diff is empty / no-op"],
            "risk_notes": [],
        }

    # 2. LLM Critic review
    critic_sys = (
        "You are the strict RRSI Anti-Overfitting Critic (`references/critic.md`, arXiv:2609.24972v2) for a GPU Kernel Optimization Agent Harness. "
        "Note: In this system, the harness (`skills/rrsi-harness/SKILL.md`, `config.yaml`, `tools/*`, `skills/*`) is a Markdown Skill package "
        "read and executed directly by an LLM agent, so clear Markdown procedure rules and `config.yaml` directives ARE executable harness logic (not degenerate prose). "
        "Furthermore, general GPU kernel engineering techniques (shared-memory padding, tiling, WMMA/Tensor Cores, vectorization, budget checkpoints, `kb-eval` workflow) "
        "are valid domain-general capability improvements — Rule 1 (LEAKAGE) is violated ONLY if the diff hardcodes specific benchmark task IDs, specific problem tensor dimensions, or precomputed outputs. "
        "Review the harness diff against the 7 rejection rules: "
        "1. LEAKAGE / TASK-SPECIALIZATION, 2. DEGENERATE, 3. GRADER GAMING, 4. UNDECLARED BUNDLING, "
        "5. RUNTIME MEMORY/SKILL LEAKAGE, 6. UNBOUNDED WORK, 7. RUNTIME OR CONTRACT BREAK. "
        "Return STRICT JSON only: {\"verdict\": \"accept\" | \"reject\", \"reasons\": [\"...\"], \"risk_notes\": [\"...\"]}"
    )
    critic_user = (
        f"CANDIDATE SUMMARY: {summary}\n"
        f"=== DECLARED EDITS ===\n{json.dumps(declared_edits, indent=2)}\n\n"
        f"=== DIFF ===\n{diff_text}\n\n"
        f"=== STATE FILES ===\n{state_files_text}\n"
    )
    for _ in range(3):
        try:
            verdict_obj = llm.complete_json(critic_sys, critic_user)
            v = str(verdict_obj.get("verdict") or "").strip().lower()
            if v in ("accept", "reject"):
                return {
                    "verdict": v,
                    "reasons": list(verdict_obj.get("reasons") or []),
                    "risk_notes": list(verdict_obj.get("risk_notes") or []),
                }
        except Exception:
            continue
    return {
        "verdict": "reject",
        "reasons": ["Unparseable Critic verdict after 3 attempts"],
        "risk_notes": [],
    }


def run_rrsi_round_propose_and_screen(
    *,
    round_t: int,
    total_rounds: int,
    incumbent_files: dict[str, str],
    incumbent_evidences: list[dict[str, Any]],
    history_rows: list[dict[str, Any]],
    attribution_rows: list[dict[str, Any]],
    s_history: list[float],
    delta: float,
    llm: LLMOptimizerClient,
    out_dir: Path,
    all_task_slugs: list[str],
    b_min: int = 1,
    b_max: int = 2,
    w: int = 1,
    n_prune: int = 1,
    repair_rounds: int = 2,
) -> tuple[dict[str, str] | None, dict[str, Any]]:
    """Run RRSI Round t: Analyst F_t -> Directives (b_t, sigma_t, T_t, U_t, E_t, B_t) -> Proposer -> Critic with repairs."""
    r_dir = out_dir / "rrsi_records" / f"r{round_t}"
    r_dir.mkdir(parents=True, exist_ok=True)

    # 1. Directives calculation (`rrsi/history.py` & `rrsi/schedule.py`)
    b_t = rrsi_annealed_budget(round_t, total_rounds, b_min=b_min, b_max=b_max)
    measured_rows = [row for row in history_rows if row.get("delta_S") is not None and row.get("component") in RRSI_COMPONENTS]
    tried_t = sorted({str(row["component"]) for row in measured_rows})
    untried_t = [c for c in RRSI_COMPONENTS if c not in tried_t]

    if len(s_history) > w:
        sigma_t = 1 if (s_history[-1] - s_history[-1 - w]) <= delta else 0
    else:
        sigma_t = 0

    b_prune: list[dict[str, Any]] = []
    for comp in tried_t:
        recent = [float(row["delta_S"]) for row in measured_rows if row["component"] == comp and (round_t - int(row["t"])) <= n_prune]
        g_val = max(recent) if recent else -math.inf
        if g_val <= 0.0:
            accepted_in_incumbent = [
                {
                    "t": row.get("t"),
                    "id": row.get("edit_id") or row.get("id") or f"r{row.get('t')}",
                    "hypothesis": row.get("hypothesis") or "",
                }
                for row in history_rows
                if row.get("component") == comp and row.get("outcome") == "accepted"
            ]
            b_prune.append(
                {
                    "component": comp,
                    "recent_best_gain": round(g_val, 6) if math.isfinite(g_val) else None,
                    "accepted_edits_in_incumbent": accepted_in_incumbent,
                }
            )

    if sigma_t == 1 and untried_t:
        e_t = (
            f"STALL: the incumbent has not moved by more than the noise band over the last rounds. "
            f"1 candidate slot this round is RESERVED for exploratory edits on components never exercised: {untried_t}."
        )
    elif untried_t:
        e_t = f"Components not yet exercised in this run: {untried_t}. Not mandatory this round (sigma_t = 0)."
    else:
        e_t = "Every component in K has been exercised at least once."

    directives = {
        "t": round_t,
        "b_t": b_t,
        "sigma_t": sigma_t,
        "T_t": tried_t,
        "U_t": untried_t,
        "B_t": b_prune,
        "E_t": e_t,
    }
    (r_dir / "directives.json").write_text(json.dumps(directives, indent=2) + "\n", encoding="utf-8")

    # 2. Three-Lens Analyst F_t
    analyst_sys = (
        "You are the RRSI Three-Lens Analyst (`references/training.md` §Run the training experiment). "
        "Analyze the incumbent's execution traces without seeing any rubric. Rank failure modes, name capability gaps, "
        "list success habits that must not be broken, and provide per-task digests. "
        "Reply with strict JSON: {\"failure_modes\": [\"...\"], \"capability_gaps\": [\"...\"], \"success_habits\": [\"...\"], \"digests\": [{\"task\": \"...\", \"digest\": \"...\"}]}"
    )
    analyst_reply = llm.complete_json(analyst_sys, json.dumps({"evidences": incumbent_evidences}, indent=2))
    (r_dir / "analysis_report.json").write_text(json.dumps(analyst_reply, indent=2) + "\n", encoding="utf-8")

    # 3. Proposer + Critic loop (with up to repair_rounds repairs)
    objections_block = ""
    candidate_files = dict(incumbent_files)
    final_edits: list[dict[str, Any]] = []
    critic_result: dict[str, Any] = {"verdict": "reject", "reasons": ["not run"], "risk_notes": []}
    diff_text = ""

    for attempt_idx in range(repair_rounds + 1):
        proposer_sys = (
            "You are the RRSI Harness Proposer (`references/proposer.md`, arXiv:2609.24972v2). "
            f"You may ship AT MOST b_t={b_t} independent edit(s). "
            "Rules: 1) No task-specific names, slugs, or magic constants. 2) No grader contact. 3) No degenerate edits. "
            "4) Tag each edit with its component in K. "
            "Return strict JSON: {\"action\": \"done\", \"summary\": \"...\", \"edits\": [{\"id\": \"C1\", \"component\": \"prompt|control_flow|config|output_plumbing|context_mgmt|client_tool|skill|memory|subagent\", \"hypothesis\": \"...\", \"targets_mode\": \"...\", \"why_not_lower_lever\": \"...\", \"trigger_condition\": \"...\", \"predicted_affected\": [\"...\"], \"retroactive_check\": \"...\", \"regression_risk\": \"...\"}], \"updated_files\": {\"skills/rrsi-harness/SKILL.md\": \"...\"}}"
        )
        proposer_user = (
            f"=== DIRECTIVES ===\n{json.dumps(directives, indent=2)}\n\n"
            f"=== EDIT HISTORY L_t ===\n{json.dumps(history_rows[-20:], indent=2)}\n\n"
            f"=== ATTRIBUTION SCOREBOARD ===\n{json.dumps(attribution_rows[-10:], indent=2)}\n\n"
            f"=== THREE-LENS ANALYSIS REPORT F_t ===\n{json.dumps(analyst_reply, indent=2)}\n\n"
            f"=== INCUMBENT HARNESS SOURCE H_t ===\n{json.dumps(incumbent_files, indent=2)}\n"
            f"{objections_block}"
        )
        prop_reply = llm.complete_json(proposer_sys, proposer_user)
        (r_dir / f"proposer_attempt_{attempt_idx}.json").write_text(json.dumps(prop_reply, indent=2) + "\n", encoding="utf-8")

        raw_edits = list(prop_reply.get("edits") or [])
        updated_map = prop_reply.get("updated_files") or {}
        next_files = dict(incumbent_files)
        for rel_p, content in updated_map.items():
            if isinstance(rel_p, str) and isinstance(content, str) and rel_p.startswith(("skills/rrsi-harness/", "AGENTS.md")):
                next_files[rel_p] = content

        # Compute unified diff across harness files
        diffs: list[str] = []
        for k in sorted(set(incumbent_files.keys()) | set(next_files.keys())):
            old_lines = incumbent_files.get(k, "").splitlines(keepends=True)
            new_lines = next_files.get(k, "").splitlines(keepends=True)
            if old_lines != new_lines:
                diffs.extend(difflib.unified_diff(old_lines, new_lines, fromfile=f"a/{k}", tofile=f"b/{k}"))
        diff_text = "".join(diffs)

        # Normalize component tags from diff
        final_edits = []
        for idx, ed in enumerate(raw_edits, start=1):
            decl_comp = str(ed.get("component") or "prompt")
            norm_comp = rrsi_normalize_component_tag(decl_comp, diff_text)
            ed_copy = dict(ed)
            ed_copy["id"] = str(ed.get("id") or f"C{idx}")
            ed_copy["declared_component"] = decl_comp
            ed_copy["component"] = norm_comp
            final_edits.append(ed_copy)

        # Deterministic Algorithm 1 structural gates before spending Critic / measurement
        pre_gate_errors: list[str] = []
        if len(raw_edits) == 0:
            pre_gate_errors.append("No edits declared: Proposer must return at least 1 edit in `edits`.")
        elif len(raw_edits) > b_t:
            pre_gate_errors.append(
                f"Over annealed L0 budget: proposed {len(raw_edits)} edits, max allowed b_t={b_t}."
            )
        if not diff_text.strip():
            pre_gate_errors.append("Candidate diff is empty / no-op across `updated_files`.")
        if sigma_t == 1 and untried_t and not any(ed["component"] in untried_t for ed in final_edits):
            pre_gate_errors.append(
                f"Missing reserved exploration slot: sigma_t=1 requires at least one edit whose diff-verified "
                f"component is in untried_t={untried_t}. (Structural components `client_tool`, `skill`, `memory`, "
                "`subagent` require real changes to their corresponding files/markers, otherwise they normalize to `prompt`.)"
            )

        if pre_gate_errors:
            critic_result = {
                "verdict": "reject",
                "reasons": pre_gate_errors,
                "risk_notes": [],
            }
            (r_dir / f"critic_attempt_{attempt_idx}.json").write_text(json.dumps(critic_result, indent=2) + "\n", encoding="utf-8")
            candidate_files = next_files
            objections_block = (
                f"\n\n=== REVIEWER OBJECTIONS (Repair {attempt_idx + 1}/{repair_rounds}) ===\n"
                f"{json.dumps(critic_result, indent=2)}\n"
                "Fix the budget / exploration / diff issues listed above and return the strict JSON."
            )
            continue

        state_files_text = next_files.get("skills/rrsi-harness/state/notes.yaml", "")
        critic_result = rrsi_critic_screen(
            summary=str(prop_reply.get("summary") or "RRSI candidate"),
            declared_edits=final_edits,
            diff_text=diff_text,
            state_files_text=state_files_text,
            all_task_slugs=all_task_slugs,
            llm=llm,
        )
        (r_dir / f"critic_attempt_{attempt_idx}.json").write_text(json.dumps(critic_result, indent=2) + "\n", encoding="utf-8")

        if critic_result["verdict"] == "accept":
            candidate_files = next_files
            (r_dir / "diff.patch").write_text(diff_text, encoding="utf-8")
            break

        candidate_files = next_files
        objections_block = (
            f"\n\n=== REVIEWER OBJECTIONS (Repair {attempt_idx + 1}/{repair_rounds}) ===\n"
            f"{json.dumps(critic_result, indent=2)}\n"
            "Fix ONLY what the objections require (remove any task identifier or forbidden token, ensure non-empty valid diff) and return the done JSON."
        )

    if critic_result["verdict"] != "accept":
        return None, {
            "directives": directives,
            "critic": critic_result,
            "edits": final_edits,
            "diff": diff_text,
            "outcome": "critic_reject",
        }

    return candidate_files, {
        "directives": directives,
        "critic": critic_result,
        "edits": final_edits,
        "diff": diff_text,
        "outcome": "screened",
    }
