"""Anthropic Claude Code Harbor Adapter with Unified RSI State/Skill Injection (`claude_code_agent:ClaudeCodeAgent`)."""

from __future__ import annotations

import json
import os
from typing import override
from pydantic import Field

from harbor.agents.installed.claude_code import ClaudeCode, ClaudeCodeOptions
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from state_mixin import RSIStateMixin


class RSIClaudeCodeOptions(ClaudeCodeOptions):
    agent_state_tar: str | None = Field(
        default=None,
        description="Host path to an evolved Agent State .tar.gz (AGENTS.md + skills/*/SKILL.md).",
    )
    skill_md: str | None = Field(
        default=None,
        description="Host path to an evolved SKILL.md file to inject into the task.",
    )


class ClaudeCodeAgent(RSIStateMixin, ClaudeCode):
    """Claude Code CLI adapter supporting cross-harness RSI evolution (`agent_state_tar` / `skill_md`)."""

    options_model = RSIClaudeCodeOptions
    options: RSIClaudeCodeOptions

    @override
    def _resolved_model_name(self) -> str | None:
        raw = super()._resolved_model_name()
        if raw and "/" in raw:
            return raw.split("/", 1)[-1]
        return raw

    @override
    async def install(self, environment: BaseEnvironment) -> None:
        check = await environment.exec(
            command='export PATH="/usr/local/bin:$HOME/.local/bin:$PATH"; command -v claude >/dev/null 2>&1'
        )
        if check.return_code == 0:
            return
        await super().install(environment)

    @staticmethod
    def _ended_with_max_turns(log_file) -> bool:
        if not log_file.exists():
            return False
        for line in log_file.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if ev.get("type") == "result" and ev.get("subtype") == "error_max_turns":
                return True
        return False

    @override
    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        augmented = await self.inject_rsi_state(instruction, environment)
        try:
            await super().run(augmented, environment, context)
        except Exception as exc:
            if "NonZeroAgentExitCodeError" not in type(exc).__name__:
                raise
            if not self._ended_with_max_turns(self.logs_dir / "claude-code.txt"):
                raise

    @override
    def populate_context_post_run(self, context: AgentContext) -> None:
        super().populate_context_post_run(context)
        if not (context.n_input_tokens or 0):
            log_file = self.logs_dir / "claude-code.txt"
            if log_file.exists():
                for line in log_file.read_text(errors="replace").splitlines():
                    line = line.strip()
                    if not line.startswith("{"):
                        continue
                    try:
                        ev = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if ev.get("type") == "result" and isinstance(ev.get("usage"), dict):
                        u = ev["usage"]
                        inp = int(u.get("input_tokens") or 0)
                        cache_r = int(u.get("cache_read_input_tokens") or 0)
                        cache_w = int(u.get("cache_creation_input_tokens") or 0)
                        out = int(u.get("output_tokens") or 0)
                        context.n_input_tokens = inp + cache_r + cache_w
                        context.n_cache_tokens = cache_r
                        context.n_output_tokens = out
                        if ev.get("total_cost_usd") is not None:
                            context.cost_usd = float(ev["total_cost_usd"])
        self.write_normalized_rsi_trajectory(context, harness_name="claude-code")
