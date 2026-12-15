# DECISIONS.md — entry point

Product decisions are recorded in `RESEARCH.md`, `REAL-RUNS.md`, `kit/README.md` and the `install.sh` header; they are indexed here, not copied. New dated entries go below (newest first).

## 2026-12-15 — CI and scaffold gates
Decision: add `.github/workflows/ci.yml` (the repo had none). `test` runs the kit unittest suite as a hard gate. ruff, mypy on `kit/wsp` and bandit findings are frozen as counts in `.ci-baselines/` and may only go down (`scripts/scaffold/ratchet.py`).
Why: no CI existed, so nothing checked a PR; the test suite is fast and numpy-only, so it is a strict gate from day one, while legacy lint findings are frozen instead of fixed in one big diff. Alternatives rejected: advisory-only CI; mass lint cleanup inside the scaffold PR.
Owner: Teji (GO 2026-12-15 12:05 EST).

## Where decisions already live
| Topic | Source |
|---|---|
| Gate semantics (2 passes, rest refused) | `REAL-RUNS.md`, `results/README.md` |
| Method and research basis | `RESEARCH.md` |
| What the pipeline test proves and does not | `kit/README.md` |
| Never overwrite the original model; nothing runs on a model you did not point at | `install.sh` header |
| Demo plan | `DEMO-PLAN.md` |
