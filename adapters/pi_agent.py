"""Pi Coding Agent Harbor Adapter with Unified RSI State/Skill Injection (`pi_agent:PiAgent`)."""

from __future__ import annotations

from typing import override
from pydantic import Field

from harbor.agents.installed.pi import Pi, PiOptions
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from state_mixin import RSIStateMixin


class RSIPiOptions(PiOptions):
    agent_state_tar: str | None = Field(
        default=None,
        description="Host path to an evolved Agent State .tar.gz (AGENTS.md + skills/*/SKILL.md).",
    )
    skill_md: str | None = Field(
        default=None,
        description="Host path to an evolved SKILL.md file to inject into the task.",
    )


class PiAgent(RSIStateMixin, Pi):
    """Pi Coding Agent adapter supporting cross-harness RSI evolution (`agent_state_tar` / `skill_md`)."""

    options_model = RSIPiOptions
    options: RSIPiOptions

    @override
    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        augmented = await self.inject_rsi_state(instruction, environment)
        if not getattr(self.options, "model_api", None):
            self.options.model_api = "openai-completions"
        await super().run(augmented, environment, context)

    @override
    def populate_context_post_run(self, context: AgentContext) -> None:
        super().populate_context_post_run(context)
        self.write_normalized_rsi_trajectory(context, harness_name="pi")
