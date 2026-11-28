"""Pi Coding Agent Harbor Adapter with Unified RSI State/Skill Injection (`pi_agent:PiAgent`)."""

from __future__ import annotations

import os
import re
from typing import override
from pydantic import Field

from harbor.agents.installed.pi import Pi, PiOptions
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from state_mixin import RSIStateMixin


class RSIPiOptions(PiOptions):
    max_turns: int | None = Field(
        default=None,
        description="Optional turn-budget guidance for Pi (not passed as a CLI flag).",
    )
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
    async def install(self, environment: BaseEnvironment) -> None:
        check = await environment.exec(
            command="if [ -s ~/.nvm/nvm.sh ]; then . ~/.nvm/nvm.sh; fi; command -v pi >/dev/null 2>&1"
        )
        if check.return_code == 0:
            return
        await super().install(environment)

    @override
    def _build_custom_models_json(
        self,
        access,
        model_id: str,
    ):
        models_json = super()._build_custom_models_json(access, model_id)
        if models_json and "providers" in models_json:
            for prov in models_json["providers"].values():
                api_key_ref = prov.get("apiKey")
                if isinstance(api_key_ref, str) and api_key_ref.startswith("$"):
                    prov["apiKey"] = api_key_ref[1:]
        return models_json

    @override
    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        augmented = await self.inject_rsi_state(instruction, environment)
        if getattr(self.options, "max_turns", None):
            augmented += (
                f"\n\n[Turn Budget] Complete the task within {int(self.options.max_turns)} "
                "tool-use turns and stop once verified."
            )
        if self.model_name and "/" in self.model_name:
            provider = self.model_name.split("/", 1)[0]
            env_prefix = re.sub(r"[^A-Za-z0-9]", "_", provider).upper()
            if not os.environ.get(f"{env_prefix}_API_KEY") and os.environ.get("OPENAI_API_KEY"):
                os.environ[f"{env_prefix}_API_KEY"] = os.environ["OPENAI_API_KEY"]
            if not os.environ.get(f"{env_prefix}_BASE_URL") and os.environ.get("OPENAI_BASE_URL"):
                os.environ[f"{env_prefix}_BASE_URL"] = os.environ["OPENAI_BASE_URL"]
        if not getattr(self.options, "model_api", None):
            access = self.model_connection
            if access.configured_base_url is not None:
                provider_name = (access.provider or "").lower()
                if provider_name == "anthropic" or "anthropic" in access.configured_base_url.lower():
                    self.options.model_api = "anthropic-messages"
                else:
                    self.options.model_api = "openai-completions"
        await super().run(augmented, environment, context)

    @override
    def populate_context_post_run(self, context: AgentContext) -> None:
        super().populate_context_post_run(context)
        self.write_normalized_rsi_trajectory(context, harness_name="pi")
