"""OpenAI Codex CLI Harbor Adapter with Unified RSI State/Skill Injection (`codex_agent:CodexAgent`)."""

from __future__ import annotations

from typing import Any, override
from pydantic import Field

from harbor.agents.installed.codex import Codex, CodexOptions
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from state_mixin import RSIStateMixin


class RSICodexOptions(CodexOptions):
    max_turns: int | None = Field(
        default=None,
        description="Optional turn-budget guidance for Codex (not passed as a CLI flag).",
    )
    time_budget_note: str | None = Field(
        default=None,
        description="Optional time/turn budget note prepended before the instruction.",
    )
    agent_state_tar: str | None = Field(
        default=None,
        description="Host path to an evolved Agent State .tar.gz (AGENTS.md + skills/*/SKILL.md).",
    )
    skill_md: str | None = Field(
        default=None,
        description="Host path to an evolved SKILL.md file to inject into the task.",
    )


class CodexAgent(RSIStateMixin, Codex):
    """Codex CLI adapter supporting cross-harness RSI evolution (`agent_state_tar` / `skill_md`)."""

    options_model = RSICodexOptions
    options: RSICodexOptions

    @override
    def _build_effective_config(
        self, openai_base_url: str | None = None
    ) -> dict[str, Any]:
        config = super()._build_effective_config(openai_base_url)
        if openai_base_url and "api.openai.com" not in openai_base_url:
            config.setdefault("model_provider", "custom")
            providers = config.setdefault("model_providers", {})
            if isinstance(providers, dict):
                providers.setdefault(
                    "custom",
                    {
                        "name": "Custom OpenAI Gateway",
                        "base_url": openai_base_url,
                        "env_key": "OPENAI_API_KEY",
                        "wire_api": "responses",
                    },
                )
        return config

    @override
    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        augmented = await self.inject_rsi_state(instruction, environment)
        budget_note = getattr(self.options, "time_budget_note", None)
        if budget_note and budget_note.strip():
            augmented = f"{budget_note.strip()}\n\n{augmented}"
        if getattr(self.options, "max_turns", None) and int(self.options.max_turns) > 0:
            augmented += (
                f"\n\n[Turn Budget] Complete the task within {int(self.options.max_turns)} "
                "tool-use turns and stop once verified."
            )
        await super().run(augmented, environment, context)

    @override
    def populate_context_post_run(self, context: AgentContext) -> None:
        super().populate_context_post_run(context)
        self.write_normalized_rsi_trajectory(context, harness_name="codex")
