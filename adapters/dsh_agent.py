"""DeepSeek Harness (DSH) Harbor Adapter (`dsh_agent:DSHAgent`).

Runs a multi-turn tool-using GPU kernel optimization harness inside the Harbor container:
- Supports `bash`, `read_file`, and `write_file` tools across up to `max_turns` turns.
- Encourages multi-turn iterative profiling with `kb-eval info|compile|check|bench|profile`.
- Accepts `--ak agent_state_tar=<path>` and `--ak skill_md=<path>` via `RSIStateMixin`.
- Resolves model credentials from environment (`DEEPSEEK_API_KEY` / `OPENAI_API_KEY`) or
  from the host's PenguinHarness model table (`penguin_agent.host_config.read_model_entry`)
  without ever logging secrets.
"""

from __future__ import annotations

import json
import os
import shlex
import tempfile
from pathlib import Path
from typing import Any, override

from pydantic import Field

from harbor.agents.capabilities import AgentCapabilities
from harbor.agents.installed.base import BaseInstalledAgent, with_prompt_template
from harbor.agents.options import InstalledAgentOptions
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from state_mixin import RSIStateMixin, sync_api_yaml_env


DSH_IN_CONTAINER_RUNNER = r'''#!/usr/bin/env python3
"""In-container multi-turn DeepSeek Harness (DSH) execution loop."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from openai import OpenAI

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Execute a non-interactive bash command in /workspace (e.g., kb-eval info, kb-eval compile, kb-eval check, kb-eval bench, kb-eval profile).",
            "parameters": {
                "type": "object",
                "properties": {
                    "cmd": {"type": "string", "description": "Shell command to execute."}
                },
                "required": ["cmd"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write complete file content to a path (e.g., /workspace/model_new.py).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a text file from disk.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                },
                "required": ["path"],
            },
        },
    },
]


def run_tool(name: str, args: dict) -> str:
    try:
        if name == "bash":
            cmd_str = args.get("cmd") or args.get("command") or args.get("script") or ""
            if not cmd_str.strip():
                return "[exit_code=2]\nError: missing required 'cmd' string parameter for bash tool."
            proc = subprocess.run(
                cmd_str,
                shell=True,
                executable="/bin/bash",
                cwd="/workspace",
                capture_output=True,
                text=True,
                timeout=300,
            )
            out = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
            return f"[exit_code={proc.returncode}]\n{out[-12000:]}"
        if name == "write_file":
            raw_path = args.get("path") or args.get("file_path") or args.get("filepath")
            if not raw_path:
                return "Error: missing 'path' parameter for write_file."
            p = Path(raw_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            content = args.get("content", "")
            p.write_text(content, encoding="utf-8")
            return f"Wrote {len(content)} bytes to {p}"
        if name == "read_file":
            raw_path = args.get("path") or args.get("file_path") or args.get("filepath")
            if not raw_path:
                return "Error: missing 'path' parameter for read_file."
            p = Path(raw_path)
            if not p.exists():
                return f"Error: file not found: {p}"
            return p.read_text(encoding="utf-8", errors="replace")[:16000]
        return f"Unknown tool: {name}"
    except Exception as e:
        return f"Tool execution error: {e}"


def main() -> int:
    instruction = Path("/opt/dsh/instruction.md").read_text(encoding="utf-8")
    model_id = os.environ["DSH_MODEL_ID"]
    base_url = os.environ.get("DSH_BASE_URL") or None
    api_key = os.environ.get("DSH_API_KEY") or "EMPTY"
    max_turns = int(os.environ.get("DSH_MAX_TURNS", "30"))

    log_dir = Path("/logs/agent")
    log_dir.mkdir(parents=True, exist_ok=True)
    trace_file = log_dir / "dsh_events.jsonl"
    metrics = {"n_input_tokens": 0, "n_output_tokens": 0, "n_cache_tokens": 0, "turns": 0}
    t0 = time.time()

    if not api_key or api_key == "EMPTY":
        sys.stderr.write(
            f"[DSHAgent Error] No API key configured for model '{model_id}'. "
            "Configure the model via `penguin config model add` on the host before running Harbor trials.\n"
        )
        return 2

    client = OpenAI(api_key=api_key, base_url=base_url)
    messages = [
        {
            "role": "system",
            "content": (
                f"You are DeepSeek Harness (DSH), an expert GPU kernel optimization agent running on an "
                f"active NVIDIA GPU with a strict budget of {max_turns} tool-use turns. "
                f"Write a working `/workspace/model_new.py` (`class ModelNew(nn.Module)`) early (within the first 3 turns), "
                f"verify it immediately with `kb-eval compile`, `kb-eval check`, and `kb-eval bench`, and refine `/workspace/model_new.py` "
                f"in place so `/workspace/model_new.py` is always valid. Stop once `kb-eval check` passes and `kb-eval bench` shows strong speedup."
            ),
        },
        {"role": "user", "content": instruction},
    ]

    with trace_file.open("w", encoding="utf-8") as tf:
        for turn in range(1, max_turns + 1):
            metrics["turns"] = turn
            resp = None
            last_exc = None
            for attempt in range(1, 4):
                try:
                    resp = client.chat.completions.create(
                        model=model_id,
                        messages=messages,
                        tools=TOOLS,
                        tool_choice="auto",
                    )
                    break
                except Exception as exc:
                    last_exc = exc
                    if attempt < 3:
                        time.sleep(min(2 ** attempt, 8))
            if resp is None:
                raise RuntimeError(f"DSH chat completion failed after 3 attempts: {last_exc}")
            usage = getattr(resp, "usage", None)
            if usage:
                metrics["n_input_tokens"] += getattr(usage, "prompt_tokens", 0) or 0
                metrics["n_output_tokens"] += getattr(usage, "completion_tokens", 0) or 0
                details = getattr(usage, "prompt_tokens_details", None)
                cached = 0
                if isinstance(details, dict):
                    cached = int(details.get("cached_tokens") or 0)
                elif details is not None:
                    cached = int(getattr(details, "cached_tokens", 0) or 0)
                if not cached:
                    cached = int(getattr(usage, "prompt_cache_hit_tokens", 0) or 0)
                metrics["n_cache_tokens"] += cached

            msg = resp.choices[0].message
            assistant_entry = {"role": "assistant", "content": msg.content or ""}
            rc = getattr(msg, "reasoning_content", None)
            if rc is None and hasattr(msg, "model_extra") and isinstance(msg.model_extra, dict):
                rc = msg.model_extra.get("reasoning_content")
            if rc is not None:
                assistant_entry["reasoning_content"] = rc
            tool_calls = getattr(msg, "tool_calls", None) or []
            if tool_calls:
                assistant_entry["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                    }
                    for tc in tool_calls
                ]
            messages.append(assistant_entry)
            tf.write(json.dumps({"turn": turn, "assistant": assistant_entry}) + "\n")
            tf.flush()

            if not tool_calls:
                break

            for tc in tool_calls:
                fn_name = tc.function.name
                try:
                    fn_args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    fn_args = {}
                result_str = run_tool(fn_name, fn_args)
                remaining = max_turns - turn
                has_model_new = Path("/workspace/model_new.py").exists()
                turn_footer = f"\n[Turn {turn}/{max_turns} | remaining_turns={remaining} | model_new_exists={has_model_new}]"
                if remaining <= 2 and not has_model_new:
                    turn_footer += "\n[URGENT: Write /workspace/model_new.py (`class ModelNew(nn.Module)`) immediately in your next action!]"
                tool_msg = {"role": "tool", "tool_call_id": tc.id, "content": result_str + turn_footer}
                messages.append(tool_msg)
                tf.write(json.dumps({"turn": turn, "tool": fn_name, "args": fn_args, "output": result_str[:4000]}) + "\n")
                tf.flush()

    metrics["wall_seconds"] = round(time.time() - t0, 3)
    (log_dir / "dsh_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''


class DSHOptions(InstalledAgentOptions):
    max_turns: int = Field(default=30, description="Maximum tool-use turns per task.")
    agent_state_tar: str | None = Field(
        default=None,
        description="Host path to an evolved Agent State .tar.gz (AGENTS.md + skills/*/SKILL.md).",
    )
    skill_md: str | None = Field(
        default=None,
        description="Host path to an evolved SKILL.md file to inject into the task.",
    )
    host_penguin_home: str | None = Field(default=None)
    host_project_id: str | None = Field(default=None)


class DSHAgent(RSIStateMixin, BaseInstalledAgent):
    """DeepSeek Harness (DSH) Harbor adapter supporting multi-turn `kb-eval` & RSI evolution."""

    capabilities = AgentCapabilities(atif=False, resume=False)
    options_model = DSHOptions
    options: DSHOptions

    @staticmethod
    @override
    def name() -> str:
        return "dsh"

    @override
    async def install(self, environment: BaseEnvironment) -> None:
        await self.exec_as_root(environment, command="mkdir -p /opt/dsh /logs/agent")
        with tempfile.TemporaryDirectory(prefix="dsh-install-") as tmp:
            runner_path = Path(tmp) / "dsh_runner.py"
            runner_path.write_text(DSH_IN_CONTAINER_RUNNER, encoding="utf-8")
            await environment.upload_file(runner_path, "/opt/dsh/dsh_runner.py")
        await self.exec_as_root(environment, command="chmod 755 /opt/dsh/dsh_runner.py")

    def _resolve_credentials(self) -> tuple[str, str, str]:
        if not self.model_name or "/" not in self.model_name:
            raise ValueError("Model name must be <provider>/<model_id>")
        sync_api_yaml_env(self.model_name)
        provider, model_id = self.model_name.split("/", 1)
        prov_env = provider.upper().replace("-", "_")
        if provider == "penguin-go":
            api_key = (
                os.environ.get("PENGUIN_GO_API_KEY")
                or os.environ.get("MMSP_API_KEY")
                or os.environ.get("OPENAI_API_KEY")
                or ""
            )
            base_url = (
                os.environ.get("PENGUIN_GO_BASE_URL")
                or os.environ.get("OPENAI_BASE_URL")
                or ""
            )
        elif provider == "deepseek":
            api_key = (
                os.environ.get("DEEPSEEK_API_KEY")
                or os.environ.get("OPENAI_API_KEY")
                or ""
            )
            base_url = (
                os.environ.get("DEEPSEEK_BASE_URL")
                or os.environ.get("OPENAI_BASE_URL")
                or ""
            )
        else:
            api_key = (
                os.environ.get(f"{prov_env}_API_KEY")
                or os.environ.get("OPENAI_API_KEY")
                or ""
            )
            base_url = (
                os.environ.get(f"{prov_env}_BASE_URL")
                or os.environ.get("OPENAI_BASE_URL")
                or ""
            )

        # Check API/KEY.yaml if present on host
        if not api_key:
            for candidate_yaml in (
                Path(os.environ.get("KB_API_KEY_YAML", "")).expanduser() if os.environ.get("KB_API_KEY_YAML") else None,
                Path.home() / "workspace" / "API" / "KEY.yaml",
                Path.cwd() / "API" / "KEY.yaml",
                Path(__file__).resolve().parent.parent / "API" / "KEY.yaml",
            ):
                if candidate_yaml is not None and candidate_yaml.is_file():
                    try:
                        import yaml  # type: ignore

                        cfg = yaml.safe_load(candidate_yaml.read_text(encoding="utf-8")) or {}
                        p_cfg = (cfg.get("providers") or {}).get(provider) or {}
                        raw_key = str(p_cfg.get("api_key") or "").strip()
                        if raw_key and not raw_key.startswith("${") and not raw_key.startswith("YOUR_"):
                            api_key = raw_key
                        endpoints = p_cfg.get("endpoints") or {}
                        if not base_url:
                            base_url = str(
                                endpoints.get("openai_chat")
                                or p_cfg.get("openai_compat_base_url")
                                or p_cfg.get("base_url")
                                or ""
                            )
                        break
                    except Exception:
                        pass

        if not api_key:
            try:
                from penguin_agent import host_config

                entry = host_config.read_model_entry(
                    provider,
                    model_id,
                    root=self.options.host_penguin_home,
                    project=self.options.host_project_id,
                    require_key=False,
                )
                api_key = str(entry.get("api_key") or "")
                base_url = str(entry.get("base_url") or "")
            except Exception:
                pass

        if provider == "penguin-go":
            if not base_url or base_url.rstrip("/").endswith("/api/v1"):
                base_url = "https://go.penguin.ooo/api/openai"
        elif not base_url and provider == "deepseek":
            base_url = "https://api.deepseek.com/v1"
        return model_id, api_key, base_url

    @override
    @with_prompt_template
    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        augmented = await self.inject_rsi_state(instruction, environment)
        with tempfile.TemporaryDirectory(prefix="dsh-run-") as tmp:
            inst_path = Path(tmp) / "instruction.md"
            inst_path.write_text(augmented, encoding="utf-8")
            await environment.upload_file(inst_path, "/opt/dsh/instruction.md")

        model_id, api_key, base_url = self._resolve_credentials()
        env = {
            "DSH_MODEL_ID": model_id,
            "DSH_API_KEY": api_key,
            "DSH_BASE_URL": base_url,
            "DSH_MAX_TURNS": str(self.options.max_turns),
        }
        await self.exec_as_agent(environment, command="python3 /opt/dsh/dsh_runner.py", env=env)

    @override
    def populate_context_post_run(self, context: AgentContext) -> None:
        metrics_file = self.logs_dir / "dsh_metrics.json"
        if metrics_file.exists():
            try:
                data = json.loads(metrics_file.read_text(encoding="utf-8"))
                context.n_input_tokens = int(data.get("n_input_tokens", 0))
                context.n_output_tokens = int(data.get("n_output_tokens", 0))
                context.n_cache_tokens = int(data.get("n_cache_tokens", 0))
                context.metadata = {"turns": data.get("turns"), "wall_seconds": data.get("wall_seconds")}
            except Exception:
                pass
        self.write_normalized_rsi_trajectory(context, harness_name="dsh")
