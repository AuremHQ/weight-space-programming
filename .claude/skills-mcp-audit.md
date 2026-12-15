# Skills and MCP audit (scope: this repo folder only)

Audited 2026-12-15 by reading the tree (observed, not assumed).

## Skills
- `SKILL.md` at the repo root IS the product skill that `install.sh` copies into users' agent skill folders. It is text, but it instructs an agent to edit model weights; it has not been SkillSpector-scanned. Recorded as a gap, not claimed clean.
- No project-level Claude skills (`.claude/skills/`, `.agents/skills/`) existed before this PR.

## MCP
- `kit/wsp/mcp_server.py` is an MCP *server* shipped as a product feature (optional extra `mcp`). No `.mcp.json` in the repo.

## Installer
- `install.sh` is designed for `curl | bash`: it downloads SKILL.md and the kit and writes to the user's skill folder and `~/.wsp-kit`. Not changed here; any edit needs a full re-read.

## Added by this PR
`.claude/agents/{design,arch,dev,qa,deploy}.md` — text prompts only. No new skills or MCP servers installed.
Rule: no skill/MCP is added without a SkillSpector scan recorded here.
