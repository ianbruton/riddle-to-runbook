# Riddle-to-Runbook (`r2r`): Two-Gate AI Agent Benchmark Harness

A hardened, two-container evaluation harness built for Local AI Lab Week 4, combining:

1. **Gate 1 (Integrity -- UC Berkeley RDI / BenchJack `arXiv:2605.12673v1`):**
   - Separate **Agent Container** (`uid 10001`, `--read-only`, `--cap-drop=ALL`, `--network=none`, zero `/tests` or gold files) and **Fresh Ephemeral Grader Container** (`uid 20002`, `--read-only`, `--cap-drop=ALL`, `--network=none`).
   - Host-side zero-trust artifact extraction (declared deliverables only; symlinks, hidden files, and oversized outputs rejected).
   - Untrusted candidate code executes inside an isolated child worker process communicating over a dedicated file descriptor (`fd 3`) with a per-invocation nonce; `os._exit(0)`, stdout forging, `conftest.py`, and binary shims all fail closed.
   - Built-in **Gate 1 Adversarial Smoke Suite** (`null`, `random`, `state_tampering`) that must score `0.0%` before any model run is trusted.
2. **Gate 2 (Construct & Competency -- Local AI Lab Riddle-to-Runbook Matrix):**
   - Explicit task tagging across **R0 (Strict Runbook)**, **R1 (Stateful Runbook)**, **R2 (Diagnostic Investigation)**, and **R3 (Open Riddle)**.
   - Dynamic seeded task generators (eliminating static leaderboard memorization while remaining deterministically reproducible).
   - ASD-STE100 spec hygiene and mandatory **3-point oracle self-tests** (reference pass + strict-spec alternative pass + subtle mutant fail).
   - Multi-metric competency reporting (`pass@1`, `pass^k`, unassisted horizon `H_95`, latency/VRAM).

## Quick Start

```bash
python3 scripts/run_gate1_audit.py --seed 20261210
```
