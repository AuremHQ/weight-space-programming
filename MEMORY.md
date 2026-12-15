# MEMORY.md — project knowledge index (single entry point)

Indexes what exists; replaces nothing. Add a line when you add a doc (CI fails on dead links).

## Read order
`AGENTS.md` → this file → `DECISIONS.md` → `WORKFLOWS.md` → `README.md` → `kit/README.md`.

## Product docs
- `README.md`, `SKILL.md`, `kit/README.md`, `llms.txt`, `llms-full.txt`, `docs/index.html`
- Research and plan: `RESEARCH.md`, `DEMO-PLAN.md`
- Evidence: `REAL-RUNS.md`, `results/README.md`, `runs/` (one report file per published run, e.g. `runs/qwen-clean/report.json`)

## Code
- Kit package: `kit/wsp/` (pipeline, gate, edit, diagnose, loop, merge, serve, MCP server, status)
- Tests: `kit/tests/` (unittest, numpy-only); evals: `kit/evals/`; tasks: `kit/tasks/`
- Installer: `install.sh`

## Stable facts
- Tests run from `kit/`: `PYTHONPATH=. python3 -m unittest discover -s tests` (some real-model tests skip without torch).
- Core dependency is numpy only; `mcp`, `safetensors`, and torch stack are optional extras (`kit/pyproject.toml`).
- Published runs include refused ones; refusals ship 0 weights (see `REAL-RUNS.md`).
