# WORKFLOWS.md — dev, testing, debugging, release

## Dev loop (T1 TDD)
Branch from `main` (never work on main). Failing test first, code, then the gates. Open a DRAFT PR.
```bash
cd kit && PYTHONPATH=. python3 -m unittest tests.test_kit -v         # one file
cd kit && PYTHONPATH=. python3 -m unittest discover -s tests          # what CI runs (numpy only)
```

## Gates (same as CI job names)
```bash
python3 -I scripts/scaffold/check_standards.py
ruff check . --output-format concise | python3 -I scripts/scaffold/ratchet.py ruff                  # ruff==0.17.7
mypy kit/wsp --ignore-missing-imports --follow-imports=silent --no-error-summary | python3 -I scripts/scaffold/ratchet.py mypy   # mypy==2.4.1
bandit -r kit/wsp -ll -q -f json | python3 -I scripts/scaffold/ratchet.py bandit                    # bandit==1.9.4
python3 -m pytest scripts/scaffold/tests -q
```
Lower the number in `.ci-baselines/<name>.txt` in the same PR that reduces findings. Use a clean venv with only the pinned tool so counts match CI.

## Debugging
Reproduce → isolate → one hypothesis at a time → root cause before fix; stop after 2 failed attempts and report. For a failing run, read its report file first (e.g. `runs/qwen-clean/report.json`); never edit a published report to make it match.

## Release (separate explicit GO from Teji)
Merge GO ≠ release GO. Before a release: CI green, `kit/pyproject.toml` version bumped on purpose, `install.sh` re-read, published numbers match the run report files. Never print secrets.
