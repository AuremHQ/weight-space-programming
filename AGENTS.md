# AGENTS.md — wsp-kit (weight-space-programming)

Canonical rule set for every human and AI agent here. This repo is PUBLIC: nothing private, no secrets, no internal-only details in any file. Read order: this file → `MEMORY.md` → `DECISIONS.md` → `WORKFLOWS.md`. Machine-enforced rules: `standards.config`.

## 1. What this repo is
`wsp-kit`: diagnose a small open-weight model's failure in its weights, apply one tiny edit, and let an eval gate decide whether it ships. Code: `kit/wsp/` (Python, numpy-only core; torch/transformers optional), tests `kit/tests/`, evals `kit/evals/`, tasks `kit/tasks/`, published runs `runs/`, results `results/`, skill `SKILL.md`, installer `install.sh`, docs site `docs/index.html`.

## 2. Hard gates (no exceptions)
- No push, merge, tag or release without a clear GO from Teji in chat.
- Never add override markers (`[regression-approved]`, `[bloat-approved]`, `[coverage-approved]`, `# static-grep-ok`, `[docs-only]`, `[no-test-needed]`). CI rejects them.
- No secret VALUES anywhere (public repo).
- The eval gate is the product: it must never be bypassed, weakened or made to fail open. A refused run ships 0 weights and is published, not hidden.
- An edit never overwrites the user's original model, and nothing runs on a model the user did not point it at (`install.sh` header states both).
- Numbers in `README.md`, `REAL-RUNS.md`, `results/README.md`, `llms*.txt` must match a `report.json` under `runs/`. Do not edit published run results or add numbers without a run.
- Do not change colours or visual design unless the task is explicitly a design task.
- Model change is Teji's call. Max 4 agents at once.

## 3. Engineering rules (T1–T8)
T1 failing test first (red) → green → refactor. T2 unit tests incl. edge cases (0, negative, huge, None, empty, unicode, NaN/inf, duplicates). T3 integration through the real entry point (`wsp` CLI / pipeline on the numpy demo model, no network). T4 abuse tests (gate bypass, hostile weights/eval JSON, path traversal, overwrite of original model). T5 baseline-diff failing test names against main. T6 attack table. T7 final report ends with: Security findings / Scope of improvement / Not tested. T8 never weaken, skip or delete a test.

## 4. Code standards
Smallest complete change; numpy-only core stays numpy-only (torch is an optional extra); no new dependency without a stated reason. SOLID by review (arch + qa roles). Production-ready: deterministic seeds in tests, clear errors, no silent failure, no secrets in logs.

## 5. Security (OWASP)
Model files, configs and eval files are untrusted input. No `eval`/`exec`/`pickle.load` on user-supplied files. `install.sh` is run via `curl | bash` by users: any change to it needs a full re-read and review. Honest claims only: never state that something works on models/sizes that were not run.

## 6. Accessibility
`docs/index.html`: `<html lang>`, `alt` on images, keyboard use, contrast 4.5:1, phone-width layout. CI checks lang/alt only; the rest is review.

## 7. The five agent roles
`design → arch → dev → qa → deploy` in `.claude/agents/`. `qa` is a fresh agent that did not write the code. `deploy` means release/publish and runs only on a separate explicit GO.

## 8. CI
`.github/workflows/ci.yml` (added 2026-12-15; the repo had no CI): `standards`, `lint`, `typecheck`, `security`, `test`. Test job is a real blocking gate (kit unittest suite). Lint/type/security legacy findings are frozen in `.ci-baselines/` (down only). Commands: `WORKFLOWS.md`.

## 9. Completion report
What changed, real command output, baseline diff, T6 table, T7 lists, what was NOT run. Never say "verified" without real output from the same turn.
