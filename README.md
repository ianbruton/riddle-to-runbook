# Riddle-to-Runbook (`r2r`): Two-Gate AI Agent Benchmark Harness

A hardened **three-container network-isolated evaluation harness** and competency benchmark suite for local open-weight models, combining:

1. **Gate 1 (Adversarial Harness Integrity; motivated by BenchJack `arXiv:2605.12673`):**
   - **Container #1 (`r2r-agent`, UID 10001):** `--read-only --cap-drop=ALL --security-opt no-new-privileges:true --network=none --pids-limit=256 --memory=512m`; receives only `task_manifest.json` and is destroyed (`--rm`) before execution.
   - **Zero-Trust Host Extraction:** Copies only regular file `solution.py` (mode `0444`, rejecting symlinks, path traversal, `conftest.py`, `reward.txt`, and `>64 KiB` outputs).
   - **Container #2 (`r2r-executor`, UID 30003):** Oracle-free candidate executor (`--pids-limit=128`, `--network=none`), receives stripped call inputs only (no seed, no expected answers, no `/out`), runs each call in an isolated `python3 -I -B` process group (`start_new_session=True`, `os.killpg`, `os.kill(-1, SIGKILL)` from PID 1), writes passive `outputs.json`, and is completely destroyed before grading.
   - **Container #3 (`r2r-grader`, UID 20002):** Pure-data grader that never imports or executes candidate code; runs static `ast.parse` checks on `solution.py` and grades passive `outputs.json` against hidden oracles, failing closed on missing artifacts, crashes, timeouts, or check-ID mismatches.
   - Self-audit result: **50/50 `GATE_OK`** (`gate1_audit_ledger_4tier.json`), including **0/4** on both tested Oracle Leak (V9) and Detached Verdict Forgery (V10) exploits.

2. **Gate 2 (Operational Reliability, Spec Completeness, and Cross-Family Thinking-Budget Maps):**
   - Four seed-parameterized tiers (**R0** Strict Runbook, **R1** Stateful Runbook, **R2** Diagnostic Forensics, **R3** Algorithmic Synthesis) with paired STE100-style vs. Casual Ticket prompts.
   - **Preprint v1.1 Dataset (`v1_1_data/`, 1,566 total trials across 5 models & 3 families on one RTX 3090):**
     - `v1_1_c9_3container_baseline_archive.json`: 360 hardened 3-container trials with verbatim `solution.py` archives (Bonsai 2.5, Qwen3.8, Qwen4).
     - `v1_1_c4a_3container_unclamped_controls.json`: 276 hardened 3-container trials with verbatim `solution.py` (7-seed R0 extension, R3 OFF 16K-slot, ON 16K-slot).
     - `v1_1_c4b_3container_crossfamily.json`: 216 hardened 3-container trials with verbatim `solution.py` (Google `gemma-4-26B-A4B-it` & OpenAI `gpt-oss-20b`).
     - `v1_1_c10_zero_swap_4x32k_and_prefix_cache.json`: Live `4x32K` Bonsai post-load VRAM (`14,187 MiB`), 6-task R0-R2 zero-swap escalation pilot, and 12-turn prefix-cache benchmark.
     - See `v1_1_data/DATA_DICTIONARY.md` for complete schema and arm-label documentation.

## Quick Start

```bash
# Run the 3-container Gate 1 self-audit (50/50 GATE_OK)
python3 -B scripts/run_gate1_audit.py --seed 20261210

# Regenerate Preprint v1.1 figures from bundled raw JSONs
python3 -B scripts/make_charts_v1_1.py --results-dir v1_1_data --r2r-dir . --fig-dir ./figures_out
```

## Citation / Preprint

Preprint v1.0 DOI: `10.5281/zenodo.25120610` (Preprint v1.1 supersedes v1.0 under the same concept record).
Licensed under MIT (`LICENSE`).
