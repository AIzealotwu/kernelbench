"""Unified Agent-State & Skill Injection Mixin for Cross-Harness Harbor Adapters.

Allows any Harbor `BaseInstalledAgent` (Codex, Claude Code, DSH, Pi) to consume the
exact same `agent_state_tar` (`.tar.gz` containing `AGENTS.md` and `skills/*/SKILL.md`)
or `skill_md` artifact that `penguin_agent:PenguinAgent` uses during RSI evolution
(`SkillOpt`, `SkillAdam`, `RRSI`, `RSIAgent`).
"""

from __future__ import annotations

import json
import os
import shlex
import tarfile
import tempfile
from pathlib import Path
from typing import Any

from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext


def sync_api_yaml_env(model_name: str | None = None) -> None:
    """Load API/KEY.yaml if present and populate host environment variables for Harbor agents."""
    for candidate in (
        os.environ.get("KB_API_KEY_YAML", ""),
        str(Path.home() / "workspace" / "API" / "KEY.yaml"),
        str(Path(__file__).resolve().parent.parent / "API" / "KEY.yaml"),
    ):
        if not candidate:
            continue
        p = Path(candidate)
        if not p.is_file():
            continue
        raw_text = p.read_text(encoding="utf-8")
        data: dict[str, Any] | None = None
        try:
            import yaml  # type: ignore

            loaded = yaml.safe_load(raw_text)
            if isinstance(loaded, dict):
                data = loaded
        except Exception:
            import re

            provs: dict[str, dict[str, str]] = {}
            cur_prov: str | None = None
            for line in raw_text.splitlines():
                m_prov = re.match(r"^\s{2}([a-zA-Z0-9_-]+):\s*$", line)
                if m_prov and m_prov.group(1) in ("penguin-go", "deepseek", "google", "openai"):
                    cur_prov = m_prov.group(1)
                    provs[cur_prov] = {}
                elif cur_prov:
                    m_kv = re.match(r'^\s{4}(api_key|base_url):\s*["\']?([^"\'#\s]+)["\']?', line)
                    if m_kv:
                        provs[cur_prov][m_kv.group(1)] = m_kv.group(2)
            data = {"providers": provs}
        if not isinstance(data, dict):
            continue
        providers = data.get("providers") or {}
        if not isinstance(providers, dict):
            continue
        env_map = {
            "penguin-go": "PENGUIN_GO_API_KEY",
            "deepseek": "DEEPSEEK_API_KEY",
            "google": "GEMINI_API_KEY",
            "openai": "OPENAI_API_KEY",
        }
        for prov_key, env_var in env_map.items():
            prov_cfg = providers.get(prov_key)
            if isinstance(prov_cfg, dict):
                raw = str(prov_cfg.get("api_key") or "").strip()
                if raw and not raw.startswith("${") and not raw.startswith("YOUR_"):
                    os.environ.setdefault(env_var, raw)
        pg_key = os.environ.get("PENGUIN_GO_API_KEY", "")
        if pg_key and model_name and model_name.startswith("penguin-go/"):
            os.environ.setdefault("PENGUIN_GO_BASE_URL", "https://go.penguin.ooo/api/openai")
            os.environ.setdefault("OPENAI_API_KEY", pg_key)
            os.environ.setdefault("OPENAI_BASE_URL", "https://go.penguin.ooo/api/openai")
            os.environ.setdefault("ANTHROPIC_API_KEY", pg_key)
            os.environ.setdefault("ANTHROPIC_BASE_URL", "https://go.penguin.ooo/api/anthropic")
            os.environ.setdefault("GEMINI_API_KEY", pg_key)
        break

    try:
        from harbor.agents import model_connection

        model_connection.PROVIDERS.setdefault(
            "penguin-go",
            model_connection.ProviderAccess(
                ("PENGUIN_GO_API_KEY", "OPENAI_API_KEY"),
                "https://go.penguin.ooo/api/openai",
                ("PENGUIN_GO_BASE_URL", "OPENAI_BASE_URL"),
            ),
        )
    except Exception:
        pass


sync_api_yaml_env()


_STATE_ALLOWED_SUFFIXES = (".md", ".yaml", ".yml", ".json", ".toml", ".py", ".sh", ".txt")


def extract_state_markdown_bundle(
    agent_state_tar: str | None = None,
    skill_md: str | None = None,
) -> tuple[str, dict[str, str]]:
    """Extract AGENTS.md and skills/<name>/{SKILL.md,config.yaml,tools/*,state/*,...} from a tarball or file path.

    Returns:
        (combined_markdown_prefix, relative_files_map)
    """
    files_map: dict[str, str] = {}
    sections: list[str] = []

    if agent_state_tar:
        tar_path = Path(agent_state_tar).expanduser().resolve()
        if not tar_path.exists():
            raise FileNotFoundError(f"agent_state_tar not found: {tar_path}")
        with tarfile.open(tar_path, "r:*") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                rel = member.name
                while rel.startswith("./"):
                    rel = rel[2:]
                rel = rel.lstrip("/")
                if not rel or Path(rel).name in (".vault.toml", ".project_config.toml"):
                    continue
                if rel == "AGENTS.md" or rel.endswith("/SKILL.md") or rel.endswith(_STATE_ALLOWED_SUFFIXES):
                    fobj = tf.extractfile(member)
                    if fobj is not None:
                        text = fobj.read().decode("utf-8", errors="replace").strip()
                        if text:
                            files_map[rel] = text

    if skill_md:
        s_path = Path(skill_md).expanduser().resolve()
        if not s_path.exists():
            raise FileNotFoundError(f"skill_md not found: {s_path}")
        text = s_path.read_text(encoding="utf-8", errors="replace").strip()
        if text:
            files_map["skills/evolved-kernel-skill/SKILL.md"] = text

    if "AGENTS.md" in files_map:
        sections.append(f"<!-- Evolved AGENTS.md -->\n{files_map['AGENTS.md']}")

    for rel_path in sorted(files_map.keys()):
        if rel_path == "AGENTS.md":
            continue
        if rel_path.endswith(".md"):
            sections.append(f"<!-- Evolved Skill: {rel_path} -->\n{files_map[rel_path]}")
        else:
            lang = Path(rel_path).suffix.lstrip(".")
            sections.append(f"<!-- Evolved State File: {rel_path} -->\n```{lang}\n{files_map[rel_path]}\n```")

    combined = "\n\n".join(sections).strip()
    return combined, files_map


class RSIStateMixin:
    """Mixin for Harbor BaseInstalledAgent subclasses supporting RSI state/skill handoff."""

    async def inject_rsi_state(
        self,
        instruction: str,
        environment: BaseEnvironment,
    ) -> str:
        sync_api_yaml_env(getattr(self, "model_name", None))
        opts = getattr(self, "options", None)
        agent_state_tar = getattr(opts, "agent_state_tar", None)
        skill_md = getattr(opts, "skill_md", None)
        if not agent_state_tar and not skill_md:
            return instruction

        combined_md, files_map = extract_state_markdown_bundle(
            agent_state_tar=agent_state_tar,
            skill_md=skill_md,
        )
        if not combined_md:
            return instruction

        # Upload extracted AGENTS.md / CLAUDE.md / skills into /workspace and $HOME
        with tempfile.TemporaryDirectory(prefix="rsi-state-") as tmp:
            tmp_dir = Path(tmp)
            combined_file = tmp_dir / "AGENTS.md"
            combined_file.write_text(combined_md + "\n", encoding="utf-8")
            await environment.upload_file(combined_file, "/workspace/AGENTS.md")
            await environment.upload_file(combined_file, "/workspace/CLAUDE.md")

            for rel, content in files_map.items():
                if rel.startswith("skills/"):
                    local_skill = tmp_dir / rel
                    local_skill.parent.mkdir(parents=True, exist_ok=True)
                    local_skill.write_text(content + "\n", encoding="utf-8")
                    remote_skill = f"/opt/rsi-state/{rel}"
                    await self.exec_as_root(
                        environment,
                        command=f"mkdir -p {shlex.quote(str(Path(remote_skill).parent))}",
                    )
                    await environment.upload_file(local_skill, remote_skill)

        await self.exec_as_root(
            environment,
            command=(
                "mkdir -p /root/.agents/skills /root/.claude /logs/agent && "
                "cp -f /workspace/AGENTS.md /root/.claude/CLAUDE.md 2>/dev/null || true && "
                "if [ -d /opt/rsi-state/skills ]; then cp -r /opt/rsi-state/skills/* /root/.agents/skills/ 2>/dev/null || true; fi && "
                "find /opt/rsi-state/skills /root/.agents/skills -type f -name '*.sh' -exec chmod +x {} + 2>/dev/null || true && "
                "printf '%s\\n' 'injected_files:' > /logs/agent/rsi-state-manifest.txt && "
                "find /opt/rsi-state -type f >> /logs/agent/rsi-state-manifest.txt 2>/dev/null || true"
            ),
        )

        augmented_instruction = (
            "# Evolved Agent State & GPU Kernel Optimization Skill\n\n"
            "Follow the evolved optimization guidelines and domain playbook below while solving this task:\n\n"
            f"{combined_md}\n\n"
            "---\n\n"
            f"{instruction}"
        )
        return augmented_instruction

    def write_normalized_rsi_trajectory(self, context: AgentContext, harness_name: str) -> None:
        """Write a standardized `/logs/agent/rsi_trajectory.json` summary for RSI reflectors."""
        logs_dir: Path = getattr(self, "logs_dir", Path("/logs/agent"))
        logs_dir.mkdir(parents=True, exist_ok=True)
        raw_Snippets: list[str] = []
        for candidate_log in sorted(logs_dir.glob("*")):
            if candidate_log.is_file() and candidate_log.suffix in (".txt", ".json", ".jsonl", ".log"):
                if candidate_log.name == "rsi_trajectory.json":
                    continue
                try:
                    txt = candidate_log.read_text(encoding="utf-8", errors="replace")
                    if txt.strip():
                        raw_Snippets.append(f"=== {candidate_log.name} ===\n{txt[-12000:]}")
                except OSError:
                    pass

        summary: dict[str, Any] = {
            "harness": harness_name,
            "model_name": getattr(self, "model_name", None),
            "n_input_tokens": context.n_input_tokens,
            "n_output_tokens": context.n_output_tokens,
            "n_cache_tokens": context.n_cache_tokens,
            "cost_usd": context.cost_usd,
            "metadata": context.metadata or {},
            "log_tail": "\n\n".join(raw_Snippets)[-24000:],
        }
        (logs_dir / "rsi_trajectory.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
