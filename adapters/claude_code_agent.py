"""Anthropic Claude Code Harbor Adapter with Unified RSI State/Skill Injection (`claude_code_agent:ClaudeCodeAgent`)."""

from __future__ import annotations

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
    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        augmented = await self.inject_rsi_state(instruction, environment)
        await super().run(augmented, environment, context)

    @override
    def populate_context_post_run(self, context: AgentContext) -> None:
        super().populate_context_post_run(context)
        self.write_normalized_rsi_trajectory(context, harness_name="claude-code")
