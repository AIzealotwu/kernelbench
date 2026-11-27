#!/usr/bin/env python3
"""Unit tests for the Official RSI Engines (`skillopt`, `skilladam`, `rrsi`) and Clean Runner."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "rsi_bridge"))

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


if __name__ == "__main__":
    unittest.main()
