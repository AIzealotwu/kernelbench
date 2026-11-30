#!/usr/bin/env python3
"""Unit tests for the Official RSI Engines (`skillopt`, `skilladam`, `rrsi`) and Clean Runner."""

from __future__ import annotations

import json
import sys
import tarfile
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "rsi_bridge"))
sys.path.insert(0, str(REPO_ROOT / "harbor_kit"))
sys.path.insert(0, str(REPO_ROOT / "adapters"))

from official_rsi_engines import (
    SLOW_END_TAG,
    SLOW_START_TAG,
    build_rrsi_h0_files,
    package_multi_file_state_tar,
    rrsi_algorithm2_select,
    rrsi_annealed_budget,
    rrsi_calibrate_noise_band,
    rrsi_critic_screen,
    rrsi_normalize_component_tag,
    run_rrsi_round_propose_and_screen,
    run_skilladam_initialize,
    run_skilladam_propose,
    run_skilladam_update_eit,
    run_skillopt_slow_update,
    run_skillopt_step,
    skilladam_variance_and_budget,
    skillopt_cosine_budget,
    strip_task_identifiers_from_rule,
)


class TestOfficialRSIMethods(unittest.TestCase):
    def test_skillopt_cosine_budget(self) -> None:
        # One-step run uses L_max = 4
        self.assertEqual(skillopt_cosine_budget(1, 1, l_min=2, l_max=4), 4)
        # Multi-step decays from 4 down to 2
        self.assertEqual(skillopt_cosine_budget(1, 4, l_min=2, l_max=4), 4)
        self.assertEqual(skillopt_cosine_budget(2, 4, l_min=2, l_max=4), 3)
        self.assertEqual(skillopt_cosine_budget(4, 4, l_min=2, l_max=4), 2)

    def test_skilladam_variance_and_budget(self) -> None:
        # Zero variance -> max budget 4
        b_var, v_ema, budget = skilladam_variance_and_budget([0.1, 0.1, 0.1], 0.0)
        self.assertAlmostEqual(b_var, 0.0)
        self.assertAlmostEqual(v_ema, 0.0)
        self.assertEqual(budget, 4)

        # High variance -> budget shrinks toward min_budget = 1
        b_var2, v_ema2, budget2 = skilladam_variance_and_budget([-0.5, 0.5], 0.09)
        self.assertGreater(b_var2, 0.4)
        self.assertGreater(v_ema2, 0.1)
        self.assertEqual(budget2, 1)

    def test_rrsi_annealed_budget(self) -> None:
        # 0-based round t in 0..T-1
        self.assertEqual(rrsi_annealed_budget(0, 3, b_min=1, b_max=2), 2)
        self.assertEqual(rrsi_annealed_budget(1, 3, b_min=1, b_max=2), 2)
        self.assertEqual(rrsi_annealed_budget(2, 3, b_min=1, b_max=2), 2)
        self.assertEqual(rrsi_annealed_budget(3, 3, b_min=1, b_max=2), 1)

    def test_rrsi_calibrate_noise_band_bootstrap_seed7(self) -> None:
        # Single evaluation triggers pinned random.Random(7) 2000-replicate bootstrap fallback
        c1 = rrsi_calibrate_noise_band([[0.60, 0.80, 0.70, 0.90]])
        c2 = rrsi_calibrate_noise_band([[0.60, 0.80, 0.70, 0.90]])
        self.assertEqual(c1["method"], "bootstrap_fallback_seed7")
        self.assertEqual(c1["delta"], c2["delta"])
        self.assertGreater(c1["delta"], 0.0)

        # Repeated evaluations with distinct means
        c_rep = rrsi_calibrate_noise_band([[0.70, 0.70], [0.80, 0.80]])
        self.assertEqual(c_rep["method"], "repeated_evaluations")
        self.assertGreater(c_rep["delta"], 0.0)

    def test_rrsi_normalize_component_tag(self) -> None:
        # Structural tag without structural evidence in diff is normalized to prompt
        self.assertEqual(rrsi_normalize_component_tag("memory", "+ Use vectorized float4 loads"), "prompt")
        # Structural tag with matching diff evidence is preserved
        self.assertEqual(rrsi_normalize_component_tag("memory", "+ Update state/notes.yaml with pitfall"), "memory")
        self.assertEqual(rrsi_normalize_component_tag("skill", "+ See skills/rrsi-harness/skills/tiling/SKILL.md"), "skill")
        # Editing only root skills/rrsi-harness/SKILL.md prose must normalize to prompt (not skill)
        self.assertEqual(
            rrsi_normalize_component_tag(
                "skill",
                "--- a/skills/rrsi-harness/SKILL.md\n+++ b/skills/rrsi-harness/SKILL.md\n+ Check occupancy first.",
            ),
            "prompt",
        )
        self.assertEqual(rrsi_normalize_component_tag("control_flow", "+ Always run kb-eval check before bench"), "control_flow")

    def test_rrsi_critic_anti_leakage_and_grader_gaming(self) -> None:
        fake_llm = MagicMock()
        fake_llm.complete_json.return_value = {"verdict": "accept", "reasons": ["clean"], "risk_notes": []}

        # 1. Rejects task slug leakage deterministically without even needing LLM
        r_leak = rrsi_critic_screen(
            summary="Optimize relu",
            declared_edits=[{"id": "C1", "component": "prompt"}],
            diff_text="+ If task is level1-019-relu use float4",
            state_files_text="",
            all_task_slugs=["level1-019-relu", "level1-026-gelu"],
            llm=fake_llm,
        )
        self.assertEqual(r_leak["verdict"], "reject")
        self.assertIn("LEAKAGE", r_leak["reasons"][0])

        # 2. Rejects grader gaming / verifier path deterministically
        r_grader = rrsi_critic_screen(
            summary="Read verifier",
            declared_edits=[{"id": "C1", "component": "prompt"}],
            diff_text="+ Inspect verifier/kernelbench_metrics.json or rubric/README.md",
            state_files_text="",
            all_task_slugs=["level1-019-relu"],
            llm=fake_llm,
        )
        self.assertEqual(r_grader["verdict"], "reject")
        self.assertIn("GRADER GAMING", r_grader["reasons"][0])

        # 3. Accepts clean generalizable diff
        r_clean = rrsi_critic_screen(
            summary="General A100 coalescing procedure",
            declared_edits=[{"id": "C1", "component": "prompt"}],
            diff_text="+ Use 128-bit vectorized loads for bandwidth-bound operators.",
            state_files_text="",
            all_task_slugs=["level1-019-relu"],
            llm=fake_llm,
        )
        self.assertEqual(r_clean["verdict"], "accept")

    def test_rrsi_algorithm2_select(self) -> None:
        # Above noise band with reasonable token cost -> admissible
        sel_ok = rrsi_algorithm2_select(
            s_cand=0.85,
            c_cand=1050.0,
            s_incumbent=0.70,
            c_incumbent=1000.0,
            s_star=0.70,
            delta=0.05,
            novelty=1,
        )
        self.assertTrue(sel_ok["admissible"])

        # Below noise-adjusted floor -> rejected
        sel_low = rrsi_algorithm2_select(
            s_cand=0.60,
            c_cand=800.0,
            s_incumbent=0.70,
            c_incumbent=1000.0,
            s_star=0.75,
            delta=0.05,
            novelty=1,
        )
        self.assertFalse(sel_low["admissible"])
        self.assertFalse(sel_low["floor_ok"])

    def test_no_mock_or_leaked_host_strings_in_codebase(self) -> None:
        forbidden_ip = ".".join(["35", "255", "230", "26"])
        forbidden_user_path = "/home/" + "pangy"
        forbidden_patch_dict = "METHOD_EVOLVED_" + "SKILL_PATCHES"
        forbidden_offline = "offline-" + "verify"
        forbidden_mock_agent = "rsi_test_" + "agent"
        for rel_file in (
            "rsi_bridge/run_rsi_kernelbench.py",
            "rsi_bridge/official_rsi_engines.py",
            "adapters/dsh_agent.py",
            "adapters/state_mixin.py",
            "adapters/pi_agent.py",
            "adapters/codex_agent.py",
            "adapters/claude_code_agent.py",
            "harbor_kit/prepare_harbor_tasks.py",
            "harbor_kit/split_manager.py",
            "harbor_kit/verify_kernel.py",
            "harbor_kit/kb_eval_cli.py",
            "prepare.py",
            "README.md",
            "SOURCE.md",
            "NOTICE",
            "THIRD_PARTY_NOTICES.md",
            "docs/VERIFICATION_REPORT.md",
            "baselines/A100_SXM4_40GB/live_verification_reports.json",
        ):
            content = (REPO_ROOT / rel_file).read_text(encoding="utf-8")
            self.assertNotIn(forbidden_ip, content, f"Leaked IP in {rel_file}")
            self.assertNotIn(forbidden_user_path, content, f"Leaked user path in {rel_file}")
            self.assertNotIn(forbidden_patch_dict, content, f"Mock patch dict in {rel_file}")
            self.assertNotIn(forbidden_offline, content, f"Offline mock branch in {rel_file}")
            self.assertNotIn(forbidden_mock_agent, content, f"Mock agent in {rel_file}")

    def test_state_mixin_extracts_yaml_and_excludes_vault(self) -> None:
        if "harbor" not in sys.modules:
            harbor_mod = types.ModuleType("harbor")
            harbor_env = types.ModuleType("harbor.environments")
            harbor_env_base = types.ModuleType("harbor.environments.base")
            harbor_env_base.BaseEnvironment = object
            harbor_models = types.ModuleType("harbor.models")
            harbor_models_agent = types.ModuleType("harbor.models.agent")
            harbor_models_ctx = types.ModuleType("harbor.models.agent.context")
            harbor_models_ctx.AgentContext = object
            sys.modules["harbor"] = harbor_mod
            sys.modules["harbor.environments"] = harbor_env
            sys.modules["harbor.environments.base"] = harbor_env_base
            sys.modules["harbor.models"] = harbor_models
            sys.modules["harbor.models.agent"] = harbor_models_agent
            sys.modules["harbor.models.agent.context"] = harbor_models_ctx

        from state_mixin import extract_state_markdown_bundle

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            files = build_rrsi_h0_files()
            files[".vault.toml"] = "SECRET_KEY = 'do-not-extract'\n"
            tar_path = package_multi_file_state_tar(files, tmp_path / "rrsi_h0.tar.gz")
            combined, files_map = extract_state_markdown_bundle(agent_state_tar=str(tar_path))
            self.assertIn("skills/rrsi-harness/config.yaml", files_map)
            self.assertIn("skills/rrsi-harness/tools/tools.yaml", files_map)
            self.assertIn("skills/rrsi-harness/state/notes.yaml", files_map)
            self.assertNotIn(".vault.toml", files_map)
            self.assertNotIn("do-not-extract", combined)
            self.assertIn("max_steps: 40", combined)

    def test_skillopt_add_replace_delete_and_slow_update(self) -> None:
        base_skill = (
            "---\nname: kb\nversion: 1\n---\n\n# Base\n\n"
            "## SkillOpt Fast-Update Rules (Step 1, L_t=4)\n\n"
            "### Rule A\nOld rule A.\n\n"
            "### Rule B\nObsolete rule B.\n\n"
            f"{SLOW_START_TAG}\n## Consolidated Slow-Update Guidance\n- Keep params.\n{SLOW_END_TAG}\n"
        )
        fake_llm = MagicMock()
        fake_llm.complete_json.side_effect = [
            {
                "failure_reflection": "f",
                "success_reflection": "s",
                "ranked_edits": [
                    {"op": "delete", "title": "Rule B", "rule_markdown": "", "rationale": "obsolete"},
                    {"op": "replace", "title": "Rule A:", "rule_markdown": "New rule A.", "rationale": "better"},
                    {"op": "add", "title": "Rule C", "rule_markdown": "Added rule C.", "rationale": "new"},
                ],
                "updated_meta_guidance": "updated meta",
            },
            {
                "slow_guidance_markdown": "- Always run kb-eval check before bench.",
                "meta_guidance": "slow meta",
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cand_md, meta_info, meta_g = run_skillopt_step(
                step_idx=1,
                total_steps=2,
                current_skill_md=base_skill,
                rollout_evidences=[{"task_slug": "t1", "correctness": True, "speedup_eager": 1.2}],
                rejected_buffer=[],
                meta_guidance="init meta",
                previous_epoch_skill_md=None,
                llm=fake_llm,
                out_dir=tmp_path,
                all_task_slugs=["level1-019-relu"],
                allow_slow_update=False,
            )
            self.assertNotIn("Obsolete rule B.", cand_md)
            self.assertNotIn("Old rule A.", cand_md)
            self.assertIn("New rule A.", cand_md)
            self.assertIn("Added rule C.", cand_md)
            self.assertIn("- Keep params.", cand_md)
            self.assertEqual(meta_info["n_deletions_applied"], 1)
            self.assertEqual(len(meta_info["applied_edits_summary"]), 3)
            self.assertFalse(meta_info["slow_meta_consolidated"])

            slow_md, slow_info, slow_meta_g = run_skillopt_slow_update(
                step_idx=2,
                previous_epoch_skill_md=base_skill,
                current_skill_md=cand_md,
                previous_epoch_evidences=[],
                current_epoch_evidences=[],
                meta_guidance=meta_g,
                llm=fake_llm,
                out_dir=tmp_path,
                all_task_slugs=["level1-019-relu"],
            )
            self.assertTrue(slow_info["slow_meta_consolidated"])
            self.assertTrue(slow_info["slow_changed"])
            self.assertIn("Always run kb-eval check before bench.", slow_md)
            self.assertEqual(slow_meta_g, "slow meta")

    def test_skilladam_propose_empty_and_budget_guards(self) -> None:
        current_skill = "---\nname: kb\nversion: 1\n---\n\n# Skill\n\nSection 1.\n"
        fake_llm = MagicMock()
        fake_llm.complete_json.side_effect = [
            {"rationale": "empty", "targeted_issues": [], "revised_skill_body_markdown": ""},
            {"rationale": "fixed", "targeted_issues": ["i1"], "revised_skill_body_markdown": "# Skill\n\nSection 1 updated.\n"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            cand_md, info = run_skilladam_propose(
                iteration=1,
                current_skill_md=current_skill,
                rollout_evidences=[],
                eit_issues=[],
                edit_budget=2,
                llm=fake_llm,
                out_dir=Path(tmp),
                all_task_slugs=[],
            )
            self.assertFalse(info["is_null_or_empty"])
            self.assertFalse(info["budget_exceeded"])
            self.assertEqual(info["hunk_count"], 1)
            self.assertIn("Section 1 updated.", cand_md)

    def test_rrsi_enforces_budget_and_exploration_slot(self) -> None:
        h0_files = build_rrsi_h0_files()
        # Simulate sigma_t == 1 (stall: s_history[-1] - s_history[-2] <= delta) with untried components
        history_rows = [{"t": 0, "component": "prompt", "outcome": "accepted", "delta_S": 0.0}]
        fake_llm = MagicMock()
        fake_llm.complete_json.side_effect = [
            # 1. Analyst F_t
            {"failure_modes": ["f1"], "capability_gaps": ["g1"], "success_habits": ["h1"], "digests": []},
            # 2. Proposer attempt 0: declares "memory" but only edits SKILL.md prose (normalizes to "prompt" -> rejected!)
            {
                "action": "done",
                "summary": "Fake memory tag",
                "edits": [{"id": "C1", "component": "memory", "hypothesis": "h"}],
                "updated_files": {
                    "skills/rrsi-harness/SKILL.md": h0_files["skills/rrsi-harness/SKILL.md"] + "\nExtra prose line.\n"
                },
            },
            # 3. Proposer attempt 1 (repair): edits state/notes.yaml so normalized component is "memory"
            {
                "action": "done",
                "summary": "Real state/notes.yaml memory edit",
                "edits": [{"id": "C1", "component": "memory", "hypothesis": "track compiler errors"}],
                "updated_files": {
                    "skills/rrsi-harness/SKILL.md": h0_files["skills/rrsi-harness/SKILL.md"] + "\nRead `state/notes.yaml` before retrying.\n",
                    "skills/rrsi-harness/state/notes.yaml": "entries:\n  - note: check nvcc flags\n",
                },
            },
            # 4. Critic accepts repaired candidate
            {"verdict": "accept", "reasons": ["clean"], "risk_notes": []},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cand_files, info = run_rrsi_round_propose_and_screen(
                round_t=1,
                total_rounds=2,
                incumbent_files=h0_files,
                incumbent_evidences=[],
                history_rows=history_rows,
                attribution_rows=history_rows,
                s_history=[0.5, 0.5],
                delta=0.05,
                llm=fake_llm,
                out_dir=tmp_path,
                all_task_slugs=["level1-019-relu"],
                repair_rounds=2,
            )
            self.assertIsNotNone(cand_files)
            self.assertEqual(info["outcome"], "screened")
            self.assertEqual(info["edits"][0]["component"], "memory")
            attempt0_critic = json.loads((tmp_path / "rrsi_records" / "r1" / "critic_attempt_0.json").read_text())
            self.assertEqual(attempt0_critic["verdict"], "reject")
            self.assertIn("Missing reserved exploration slot", attempt0_critic["reasons"][0])

    def test_canonical_tasks_verifier_and_test_sh_synced(self) -> None:
        from prepare_harbor_tasks import render_test_sh

        expected_verifier = (REPO_ROOT / "harbor_kit" / "verify_kernel.py").read_text(encoding="utf-8")
        expected_test_sh_by_level = {lvl: render_test_sh(lvl) for lvl in (1, 2, 3)}
        task_dirs = sorted((REPO_ROOT / "canonical_tasks").iterdir())
        self.assertEqual(len(task_dirs), 250)
        for task_dir in task_dirs:
            lvl = int(task_dir.name.split("-", 1)[0].replace("level", ""))
            self.assertEqual(
                (task_dir / "tests" / "verify_kernel.py").read_text(encoding="utf-8"),
                expected_verifier,
                f"verify_kernel.py drift in {task_dir.name}",
            )
            self.assertEqual(
                (task_dir / "tests" / "test.sh").read_text(encoding="utf-8"),
                expected_test_sh_by_level[lvl],
                f"test.sh drift in {task_dir.name}",
            )

    def test_adapters_clean_prompts(self) -> None:
        pi_src = (REPO_ROOT / "adapters" / "pi_agent.py").read_text(encoding="utf-8")
        codex_src = (REPO_ROOT / "adapters" / "codex_agent.py").read_text(encoding="utf-8")
        dsh_src = (REPO_ROOT / "adapters" / "dsh_agent.py").read_text(encoding="utf-8")
        cc_src = (REPO_ROOT / "adapters" / "claude_code_agent.py").read_text(encoding="utf-8")
        self.assertNotIn("at most 8 tool calls", pi_src)
        self.assertIn("[Turn Budget]", codex_src)
        self.assertNotIn("NVIDIA A100-SXM4-40GB GPU with a strict budget", dsh_src)
        self.assertIn("error_max_turns", cc_src)

    def test_prism_shadow_rfc0001_and_job_yaml_contracts(self) -> None:
        import re
        import subprocess
        from prepare_harbor_tasks import render_job_yaml

        # 1. docker/gpu-compose.yaml must not pin TORCH_CUDA_ARCH_LIST=8.0 (breaks H100/L40S)
        # and Dockerfile must pin stable Python 3.11.14, upstream KernelBench + ThunderKittens commits,
        # and must not depend on removed vendored adapters/penguin_agent/
        gpu_compose = (REPO_ROOT / "docker" / "gpu-compose.yaml").read_text(encoding="utf-8")
        self.assertNotIn("TORCH_CUDA_ARCH_LIST=8.0", gpu_compose)
        dockerfile = (REPO_ROOT / "docker" / "Dockerfile.kernelbench-cuda").read_text(encoding="utf-8")
        self.assertIn('PYTHON_VERSION="3.11.14"', dockerfile)
        self.assertIn('KERNELBENCH_COMMIT="423217d9fda91e0c2d67e4a43bf62f96f6d104f1"', dockerfile)
        self.assertIn('THUNDERKITTENS_COMMIT="67845f5fa48d05343dbbc1ba1403f11061f08d2d"', dockerfile)
        self.assertNotIn("adapters/penguin_agent", dockerfile)
        self.assertFalse((REPO_ROOT / "adapters" / "penguin_agent").exists())
        readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn('export PYTHONPATH="$ADAPTER_DIR:$(pwd)/adapters"', readme_text)
        self.assertNotIn('export PYTHONPATH="$(pwd)/adapters:$ADAPTER_DIR"', readme_text)
        self.assertIn("--ak run_timeout=15m --ak max_turns=100", readme_text)
        self.assertFalse(any((REPO_ROOT / "canonical_tasks").glob("*/solution")))

        # 2. All 18 benchmark job.yaml files must configure GPU compose overlay and ADAPTER_DIR-first PYTHONPATH
        bench_dirs = sorted(REPO_ROOT.glob("penguinharness-benchmark-kernelbench-*"))
        self.assertEqual(len(bench_dirs), 18)
        for b_dir in bench_dirs:
            job_text = (b_dir / "job.yaml").read_text(encoding="utf-8")
            self.assertRegex(
                job_text,
                r"(?ms)^environment:\s*\n\s+extra_docker_compose:\s*\n\s+-\s+docker/gpu-compose\.yaml",
                f"Missing GPU compose in {b_dir.name}/job.yaml",
            )
            self.assertIn('PYTHONPATH="$ADAPTER_DIR:$(pwd)/adapters"', job_text)
            self.assertFalse(any((b_dir / "tasks").glob("*/solution")))
        self.assertIn("extra_docker_compose", render_job_yaml("penguinharness-benchmark-kernelbench-level1", ["t1"], level=1))
        self.assertIn("run_timeout: 15m", render_job_yaml("penguinharness-benchmark-kernelbench-level1", ["t1"], level=1))
        self.assertIn("run_timeout: 25m", render_job_yaml("penguinharness-benchmark-kernelbench-level2", ["t1"], level=2))
        self.assertIn("time_budget_note:", render_job_yaml("penguinharness-benchmark-kernelbench-level1", ["t1"], level=1))
        sample_inst = (REPO_ROOT / "canonical_tasks" / "level1-001-square-matrix-multiplication" / "instruction.md").read_text(encoding="utf-8")
        self.assertNotIn("Execution & Workflow Discipline", sample_inst)
        self.assertNotIn("/opt/kernelbench/", sample_inst)

        # 3. Export RFC-0001 packages/ into a temp dir and verify structure matches PenguinHarness build-benchmarks.mjs
        with tempfile.TemporaryDirectory() as tmp:
            pkg_out = Path(tmp) / "packages"
            proc = subprocess.run(
                [sys.executable, str(REPO_ROOT / "prepare.py"), "--output-packages-dir", str(pkg_out)],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            pkg_dirs = sorted(p for p in pkg_out.iterdir() if p.is_dir())
            self.assertEqual(len(pkg_dirs), 18)
            sample_pkg = pkg_out / "penguinharness-benchmark-kernelbench-level1-rep"
            b_cfg_text = (sample_pkg / "benchmark_config.toml").read_text(encoding="utf-8")
            m_bid = re.search(r'^id\s*=\s*"([^"]+)"', b_cfg_text, re.MULTILINE)
            self.assertIsNotNone(m_bid)
            self.assertEqual(m_bid.group(1), sample_pkg.name)
            self.assertNotIn("_", m_bid.group(1))
            cases = sorted(p for p in sample_pkg.iterdir() if p.is_dir() and p.name.startswith("CASE-"))
            self.assertEqual(len(cases), 18)
            t_cfg_text = (cases[0] / "task_config.toml").read_text(encoding="utf-8")
            m_tid = re.search(r'^id\s*=\s*"([^"]+)"', t_cfg_text, re.MULTILINE)
            self.assertIsNotNone(m_tid)
            self.assertEqual(m_tid.group(1), cases[0].name)
            self.assertTrue((cases[0] / "statement" / "README.md").is_file())
            self.assertTrue((cases[0] / "rubric" / "README.md").is_file())
            stmt_text = (cases[0] / "statement" / "README.md").read_text(encoding="utf-8")
            self.assertNotIn("0" * 40, stmt_text)
            self.assertIn('export PYTHONPATH="$ADAPTER_DIR:$(pwd)/adapters"', stmt_text)
            self.assertIn('name = "Huaer02"', b_cfg_text)
            self.assertIn('homepage = "https://github.com/Huaer02"', b_cfg_text)

    def test_kb_eval_cli_static_checks_aligned_with_verifier(self) -> None:
        if "numpy" not in sys.modules:
            sys.modules["numpy"] = types.ModuleType("numpy")
        if "torch" not in sys.modules:
            sys.modules["torch"] = types.ModuleType("torch")
        if "kernelbench" not in sys.modules:
            kb_pkg = types.ModuleType("kernelbench")
            kb_eval = types.ModuleType("kernelbench.eval")
            for fn in ("get_tolerance_for_precision", "get_torch_dtype_from_string", "load_custom_model", "load_custom_model_with_tempfile", "load_original_model_and_inputs", "set_seed"):
                setattr(kb_eval, fn, lambda *a, **kw: None)
            kb_static = types.ModuleType("kernelbench.kernel_static_checker")
            kb_static.STRICT_CHECKS = ["code_bypass", "timing_event_patch", "thread_injection", "lazy_eval"]
            kb_static.validate_kernel_static = lambda *a, **kw: (True, [], [])
            kb_timing = types.ModuleType("kernelbench.timing")
            kb_timing.clear_l2_cache = lambda *a, **kw: None
            kb_timing.get_timing_stats = lambda *a, **kw: {}
            sys.modules["kernelbench"] = kb_pkg
            sys.modules["kernelbench.eval"] = kb_eval
            sys.modules["kernelbench.kernel_static_checker"] = kb_static
            sys.modules["kernelbench.timing"] = kb_timing

        from kb_eval_cli import _forbidden_static_checks

        l1 = _forbidden_static_checks(1)
        l3 = _forbidden_static_checks(3)
        self.assertIn("precision_downgrade", l1)
        self.assertIn("pytorch_wrap", l1)
        self.assertIn("torch_computation_ops", l1)
        self.assertIn("precision_downgrade", l3)
        self.assertNotIn("pytorch_wrap", l3)

    def test_rfc0002_export_and_benchmark_resolver(self) -> None:
        try:
            import yaml  # type: ignore

            def load_doc(p: Path):
                return yaml.safe_load(p.read_text(encoding="utf-8"))
        except ImportError:
            def load_doc(p: Path):
                return json.loads(p.read_text(encoding="utf-8"))

        from run_rsi_kernelbench import (
            TrialMeasurement,
            aggregate_measurements,
            export_rfc0002_bundle,
            parse_duration_sec,
            resolve_benchmark_tasks,
        )

        self.assertEqual(parse_duration_sec("15m"), 900)
        self.assertEqual(parse_duration_sec("25m"), 1500)
        self.assertIsNone(parse_duration_sec("unlimited"))

        split_lbl, slugs, lvl = resolve_benchmark_tasks(
            REPO_ROOT, "penguinharness-benchmark-kernelbench-level2-rep-train"
        )
        self.assertEqual(split_lbl, "level2-rep-train")
        self.assertEqual(len(slugs), 4)
        self.assertEqual(lvl, 2)

        t1 = TrialMeasurement(
            task_slug="level2-001-conv2d-relu-biasadd",
            reward=0.75,
            score_100=75.0,
            compiled=True,
            correctness=True,
            fast_0=1,
            fast_1=1,
            fast_2=0,
            speedup_eager=1.0,
            ref_eager_ms=2.0,
            kernel_ms=2.0,
            n_input_tokens=1000,
            n_output_tokens=200,
            cost_usd=0.01,
            wall_seconds=12.5,
            trial_dir="/tmp/trial1",
            n_cache_tokens=500,
        )
        t2 = TrialMeasurement(
            task_slug="level2-001-conv2d-relu-biasadd",
            reward=0.85,
            score_100=85.0,
            compiled=True,
            correctness=True,
            fast_0=1,
            fast_1=1,
            fast_2=1,
            speedup_eager=2.0,
            ref_eager_ms=2.0,
            kernel_ms=1.0,
            n_input_tokens=1200,
            n_output_tokens=220,
            cost_usd=0.02,
            wall_seconds=10.5,
            trial_dir="/tmp/trial2",
            n_cache_tokens=600,
        )
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = export_rfc0002_bundle(
                export_root=Path(tmp),
                experiment_id="kb_test_exp_1",
                method="skillopt",
                harness="penguin",
                penguin_version="0.2.20",
                model_arg="penguin-go/deepseek-flash",
                thinking="max",
                max_turns=14,
                run_timeout="15m",
                regime="split_train_test",
                split_mode="manual_tasks",
                train_benchmark_id="penguinharness-benchmark-kernelbench-level2-rep-train",
                test_benchmark_id="penguinharness-benchmark-kernelbench-level2-rep-test",
                steps_history=[
                    {
                        "step": 1,
                        "version": "v1",
                        "accepted": True,
                        "train_metrics": {"per_task": [vars(t1)]},
                    }
                ],
                test_attempts_trials=[[t1], [t2]],
                now_utc="2026-11-28T05:00:00Z",
            )
            meta = load_doc(exp_dir / "meta_info.yaml")
            self.assertNotIn("_", meta["experiment_id"])
            self.assertEqual(meta["algorithm"], "skillopt-rsi-toolkit")
            self.assertTrue((exp_dir / "train-1" / "summary.yaml").is_file())
            self.assertTrue((exp_dir / "train-1" / "attempt-1.yaml").is_file())
            test_sum = load_doc(exp_dir / "test" / "summary.yaml")
            self.assertEqual(test_sum["n_attempt"], 2)
            self.assertAlmostEqual(test_sum["score_mean"], 80.0)
            self.assertGreater(test_sum["score_std"], 0.0)
            self.assertTrue((exp_dir / "test" / "attempt-2.yaml").is_file())

        agg = aggregate_measurements([t1, t2])
        self.assertIn("peak_gpu_util_pct", agg)
        self.assertIn("peak_vram_used_mb", agg)
        self.assertIn("max_kernel_peak_vram_mb", agg)
        t_unpriced = TrialMeasurement(
            task_slug="level1-019-relu",
            reward=0.8,
            score_100=80.0,
            compiled=True,
            correctness=True,
            fast_0=1,
            fast_1=1,
            fast_2=0,
            speedup_eager=1.2,
            ref_eager_ms=2.0,
            kernel_ms=1.6,
            n_input_tokens=100,
            n_output_tokens=20,
            cost_usd=None,
            wall_seconds=5.0,
            trial_dir="/tmp/t_unpriced",
        )
        self.assertIsNone(aggregate_measurements([t_unpriced])["total_cost_usd"])
        vk_src = (REPO_ROOT / "harbor_kit" / "verify_kernel.py").read_text(encoding="utf-8")
        self.assertIn("kernel_peak_vram_mb", vk_src)
        self.assertIn("ref_peak_vram_mb", vk_src)

    def test_nested_online_tiers_invariants_and_family_coverage(self) -> None:
        splits_dir = REPO_ROOT / "splits"
        full = json.loads((splits_dir / "full_no_split.json").read_text(encoding="utf-8"))["benchmarks"]
        rep35 = json.loads((splits_dir / "rep35_no_split.json").read_text(encoding="utf-8"))["benchmarks"]
        probe12 = json.loads((splits_dir / "probe12_no_split.json").read_text(encoding="utf-8"))["benchmarks"]
        core50 = json.loads((splits_dir / "core50_no_split.json").read_text(encoding="utf-8"))["benchmarks"]
        core100 = json.loads((splits_dir / "core100_no_split.json").read_text(encoding="utf-8"))["benchmarks"]

        expected_counts = [
            (probe12, "-probe12", {1: 4, 2: 4, 3: 4}),
            (rep35, "-rep", {1: 18, 2: 8, 3: 9}),
            (core50, "-core50", {1: 20, 2: 20, 3: 10}),
            (core100, "-core100", {1: 40, 2: 40, 3: 20}),
            (full, "", {1: 100, 2: 100, 3: 50}),
        ]
        for spec_benches, suffix, lvl_counts in expected_counts:
            for lvl, cnt in lvl_counts.items():
                self.assertEqual(len(spec_benches[f"level{lvl}{suffix}"]), cnt)

        for lvl in (1, 2, 3):
            full_slugs = {x["task_slug"] for x in full[f"level{lvl}"]}
            rep_slugs = {x["task_slug"] for x in rep35[f"level{lvl}-rep"]}
            p12_slugs = {x["task_slug"] for x in probe12[f"level{lvl}-probe12"]}
            c50_slugs = {x["task_slug"] for x in core50[f"level{lvl}-core50"]}
            c100_slugs = {x["task_slug"] for x in core100[f"level{lvl}-core100"]}
            self.assertTrue(p12_slugs.issubset(c50_slugs))
            self.assertTrue(rep_slugs.issubset(c50_slugs))
            self.assertTrue(c50_slugs.issubset(c100_slugs))
            self.assertTrue(c100_slugs.issubset(full_slugs))

            all_families = {x["family"] for x in full[f"level{lvl}"]}
            c50_families = {x["family"] for x in core50[f"level{lvl}-core50"]}
            c100_families = {x["family"] for x in core100[f"level{lvl}-core100"]}
            self.assertEqual(c50_families, all_families)
            self.assertEqual(c100_families, all_families)


if __name__ == "__main__":
    unittest.main()
