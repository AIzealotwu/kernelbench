"""Cross-Harness Harbor Adapters for KernelBench & RSI Evaluation.

Provides unified Harbor `BaseInstalledAgent` adapters for:
- PenguinHarness (`penguin_agent:PenguinAgent`)
- OpenAI Codex CLI (`codex_agent:CodexAgent`)
- Anthropic Claude Code (`claude_code_agent:ClaudeCodeAgent`)
- DeepSeek Harness (`dsh_agent:DSHAgent`)
- Pi Coding Agent (`pi_agent:PiAgent`)

All five adapters accept `--ak agent_state_tar=<path>` and `--ak skill_md=<path>`
for cross-harness Recursive Self-Improvement (SkillOpt, SkillAdam, RRSI, RSIAgent).
"""
