#!/usr/bin/env python3
"""Paper #3 Two-Gate Competency Matrix Runner (RTX 3090).

Evaluates 3 local model families under Official Model-Card sampling across:
  - All 4 Riddle-to-Runbook tiers: R0, R1, R2, R3 (ASD-STE100 spec)
  - Dual-Spec Ambiguity Tax A/B arm: R0, R1, R2 (Ambiguous-Prose spec vs. STE100)
  - 3 fresh cryptographic seeds (20261211, 20261212, 20261213) x K=5 stochastic runs
    = 15 trials per (model, tier, spec_mode), 105 trials/model, 315 total trials.
  - Every candidate solution is graded strictly via the hardened two-container
    Gate 1 Docker pipeline (r2r-agent UID 10001 -> zero-trust extract -> r2r-grader UID 20002).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from r2r.runner import run_two_container_trial
from r2r.smoke_agents import write_python_cmd
from r2r.tasks import REGISTRY

import os

PRISM_SERVER = Path(os.environ.get("PRISM_SERVER", "llama-server"))
LLAMA_SERVER = Path(os.environ.get("LLAMA_SERVER", "llama-server"))
MODELS_DIR = Path(os.environ.get("MODELS_DIR", "./models"))

MODELS: dict[str, dict[str, Any]] = {
    "bonsai-2.5-27b": {
        "label": "Bonsai 2.5 27B (PTQ1_0, 5.93 GB)",
        "server": PRISM_SERVER,
        "model": Path(os.environ.get("BONSAI_GGUF", str(MODELS_DIR / "Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf"))),
        "n_slots": 5,
        "ctx_total": 81920,
        "extra_args": [
            "--cache-ram", "0",
            "--ctx-checkpoints", "4",
            "--reasoning", "auto",
            "--spec-type", "draft-mtp",
            "--spec-draft-n-min", "0",
            "--spec-draft-n-max", "3",
            "--spec-draft-p-min", "0",
        ],
        "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0},
    },
    "qwen3.8-27b-q4": {
        "label": "Qwen3.8 27B Dense (UD-Q4_K_XL, 17.66 GB)",
        "server": LLAMA_SERVER,
        "model": Path(os.environ.get("QWEN38_GGUF", str(MODELS_DIR / "Qwen3.8-27B-UD-Q4_K_XL.gguf"))),
        "n_slots": 2,
        "ctx_total": 32768,
        "extra_args": [
            "--spec-type", "draft-mtp",
            "--spec-draft-n-max", "2",
        ],
        "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0},
    },
    "qwen4-35b-a3b": {
        "label": "Qwen4 35B-A3B MoE (UD-IQ4_XS, 30 GiB)",
        "server": LLAMA_SERVER,
        "model": Path(os.environ.get("QWEN4_GGUF", str(MODELS_DIR / "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"))),
        "n_slots": 2,
        "ctx_total": 32768,
        "extra_args": [
            "-ot", "per_layer_token_embd=CPU",
            "--load-mode", "mmap",
            "--lazy-mode", "on",
            "--spec-type", "draft-mtp",
            "--spec-draft-n-max", "2",
        ],
        "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0},
    },
}

SYSTEM_PROMPT = (
    "You are an expert software engineer. Solve the task strictly according to the specification. "
    "Output ONLY the complete Python source code for `solution.py` inside a single ```python ... ``` code fence. "
    "Do not include explanations outside the code block."
)

CODE_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_python_source(text: str) -> str:
    """Extract Python source from a model response without executing anything."""
    if not text:
        return ""
    matches = CODE_FENCE_RE.findall(text)
    if matches:
        # Prefer the longest python code block (models sometimes show tiny snippet first)
        return max(matches, key=len).strip() + "\n"
    stripped = text.strip()
    if stripped.startswith(("def ", "import ", "from ", "class ", "#")):
        return stripped + "\n"
    return ""


def query_vram_mib() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return -1


def start_model_server(model_key: str, port: int, log_path: Path) -> subprocess.Popen[bytes]:
    cfg = MODELS[model_key]
    cmd = [
        str(cfg["server"]),
        "-m", str(cfg["model"]),
        "--host", "127.0.0.1",
        "--port", str(port),
        "--alias", model_key,
        "-np", str(cfg["n_slots"]),
        "-ngl", "99",
        "-fa", "on",
        "-c", str(cfg["ctx_total"]),
        "--jinja",
        "-ctk", "q8_0",
        "-ctv", "q8_0",
        *cfg["extra_args"],
    ]
    lf = open(log_path, "wb")
    return subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)


def wait_server_ready(port: int, timeout_s: int = 240) -> None:
    url = f"http://127.0.0.1:{port}/health"
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8"))
                    if data.get("status") == "ok":
                        return
        except Exception:
            pass
        time.sleep(1.5)
    raise RuntimeError(f"llama-server on port {port} failed to become ready in {timeout_s}s")


def stop_server(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def call_llm(
    port: int,
    model_key: str,
    prompt: str,
    sampling: dict[str, Any],
    call_seed: int,
    max_tokens: int = 8192,
    timeout_s: int = 360,
) -> dict[str, Any]:
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    payload = {
        "model": model_key,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": max_tokens,
        "seed": call_seed,
        **sampling,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        return {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "content": "",
            "reasoning_content": "",
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "finish_reason": "http_error",
            "llm_seconds": round(time.monotonic() - t0, 3),
        }
    dt = round(time.monotonic() - t0, 3)
    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    usage = data.get("usage") or {}
    return {
        "ok": True,
        "error": "",
        "content": msg.get("content") or "",
        "reasoning_content": msg.get("reasoning_content") or "",
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or 0),
        "finish_reason": str(choice.get("finish_reason") or ""),
        "llm_seconds": dt,
    }


def run_one_trial(
    port: int,
    model_key: str,
    family_name: str,
    seed: int,
    spec_mode: str,
    rep_idx: int,
    max_tokens: int,
) -> dict[str, Any]:
    family = REGISTRY[family_name]
    instance = family.generate(seed)
    use_ambig = spec_mode == "ambiguous"
    prompt = instance.prompt_ambiguous if use_ambig else instance.prompt_ste100
    call_seed = seed * 100 + rep_idx * 17 + (5000 if use_ambig else 0)

    llm_res = call_llm(
        port=port,
        model_key=model_key,
        prompt=prompt,
        sampling=MODELS[model_key]["sampling"],
        call_seed=call_seed,
        max_tokens=max_tokens,
    )
    src = extract_python_source(llm_res["content"])
    if not src:
        # Still grade via two-container null agent to keep fail-closed accounting uniform
        cmd = "true"
    else:
        cmd = write_python_cmd(instance.artifact_filename, src)

    verdict = run_two_container_trial(
        instance,
        agent_name=f"{model_key}_{spec_mode}_r{rep_idx}",
        agent_shell_cmd=cmd,
        use_ambiguous=use_ambig,
    )
    return {
        "model": model_key,
        "family": family_name,
        "tier": instance.tier,
        "seed": seed,
        "spec_mode": spec_mode,
        "rep": rep_idx,
        "call_seed": call_seed,
        "passed": verdict.passed,
        "passed_checks": verdict.passed_checks,
        "expected_checks": verdict.expected_checks,
        "crashed": verdict.crashed,
        "failure_reason": verdict.failure_reason,
        "failed_check_ids": [c.check_id for c in verdict.checks if not c.passed],
        "finish_reason": llm_res["finish_reason"],
        "prompt_tokens": llm_res["prompt_tokens"],
        "completion_tokens": llm_res["completion_tokens"],
        "llm_seconds": llm_res["llm_seconds"],
        "grade_seconds": verdict.wall_seconds,
        "extracted_bytes": len(src.encode("utf-8")),
        "llm_error": llm_res["error"],
    }


def summarize_results(trials: list[dict[str, Any]], vram_map: dict[str, int]) -> dict[str, Any]:
    summary: dict[str, Any] = {"vram_mib": vram_map, "by_model": {}}
    models_seen = sorted({t["model"] for t in trials})
    for m in models_seen:
        m_trials = [t for t in trials if t["model"] == m]
        by_spec: dict[str, Any] = {}
        for spec_mode in ("ste100", "ambiguous"):
            s_trials = [t for t in m_trials if t["spec_mode"] == spec_mode]
            if not s_trials:
                continue
            by_tier: dict[str, Any] = {}
            for tier in ("R0", "R1", "R2", "R3"):
                t_trials = [t for t in s_trials if t["tier"] == tier]
                if not t_trials:
                    continue
                n_total = len(t_trials)
                n_pass = sum(1 for t in t_trials if t["passed"])
                seeds = sorted({t["seed"] for t in t_trials})
                pass_all_5_seeds = 0
                seed_rates = []
                for sd in seeds:
                    sd_runs = [t for t in t_trials if t["seed"] == sd]
                    sd_pass = sum(1 for t in sd_runs if t["passed"])
                    seed_rates.append(sd_pass / len(sd_runs))
                    if len(sd_runs) >= 5 and sd_pass == len(sd_runs):
                        pass_all_5_seeds += 1
                pass_tokens = [t["completion_tokens"] for t in t_trials if t["passed"] and t["completion_tokens"] > 0]
                all_tokens = [t["completion_tokens"] for t in t_trials if t["completion_tokens"] > 0]
                pass_secs = [t["llm_seconds"] for t in t_trials if t["passed"]]
                truncs = sum(1 for t in t_trials if t["finish_reason"] == "length")
                by_tier[tier] = {
                    "n_trials": n_total,
                    "n_pass": n_pass,
                    "pass_at_1": round(n_pass / n_total, 4),
                    "pass_pow_5_empirical_seeds": pass_all_5_seeds,
                    "n_seeds": len(seeds),
                    "pass_pow_5_exact": round(pass_all_5_seeds / len(seeds), 4),
                    "pass_pow_5_iid_est": round((n_pass / n_total) ** 5, 4),
                    "mean_check_rate": round(
                        sum(t["passed_checks"] for t in t_trials)
                        / max(1, sum(t["expected_checks"] for t in t_trials)),
                        4,
                    ),
                    "truncations": truncs,
                    "median_pass_tokens": sorted(pass_tokens)[len(pass_tokens) // 2] if pass_tokens else None,
                    "mean_all_tokens": round(sum(all_tokens) / max(1, len(all_tokens)), 1),
                    "median_pass_seconds": round(sorted(pass_secs)[len(pass_secs) // 2], 2) if pass_secs else None,
                }
            by_spec[spec_mode] = by_tier
        summary["by_model"][m] = by_spec
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Paper #3 Two-Gate Competency Matrix on RTX 3090")
    ap.add_argument("--models", nargs="+", default=["bonsai-2.5-27b", "qwen3.8-27b-q4", "qwen4-35b-a3b"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[20261211, 20261212, 20261213])
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--port", type=int, default=18093)
    ap.add_argument("--out-json", type=str, default=str(REPO_ROOT / "results_competency_matrix.json"))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    for m in args.models:
        assert m in MODELS, f"Unknown model {m}"
        assert MODELS[m]["server"].exists(), f"Missing server {MODELS[m]['server']}"
        assert MODELS[m]["model"].exists(), f"Missing model {MODELS[m]['model']}"

    out_path = Path(args.out_json)
    trials: list[dict[str, Any]] = []
    vram_map: dict[str, int] = {}
    if args.resume and out_path.exists():
        prev = json.loads(out_path.read_text(encoding="utf-8"))
        trials = list(prev.get("trials") or [])
        vram_map = dict(prev.get("summary", {}).get("vram_mib") or {})
        print(f"Resumed {len(trials)} completed trials from {out_path}", flush=True)

    done_keys = {(t["model"], t["family"], t["seed"], t["spec_mode"], t["rep"]) for t in trials}

    # Build work schedule: STE100 for R0..R3, Ambiguous for R0..R2
    family_list = [
        ("r0_port_normalizer", True),
        ("r1_ledger_runbook", True),
        ("r2_incident_forensics", True),
        ("r3_modular_knapsack_riddle", False),
    ]

    if args.dry_run:
        total = 0
        for m in args.models:
            for fam, has_ambig in family_list:
                modes = ["ste100", "ambiguous"] if has_ambig else ["ste100"]
                for mode in modes:
                    for sd in args.seeds:
                        for rep in range(args.reps):
                            if (m, fam, sd, mode, rep) not in done_keys:
                                total += 1
        print(f"DRY RUN OK: {total} trials scheduled across models={args.models}, seeds={args.seeds}, reps={args.reps}")
        return 0

    log_dir = REPO_ROOT / "logs"
    log_dir.mkdir(exist_ok=True)

    for m in args.models:
        pending_jobs: list[tuple[str, int, str, int]] = []
        for fam, has_ambig in family_list:
            modes = ["ste100", "ambiguous"] if has_ambig else ["ste100"]
            for mode in modes:
                for sd in args.seeds:
                    for rep in range(args.reps):
                        if (m, fam, sd, mode, rep) not in done_keys:
                            pending_jobs.append((fam, sd, mode, rep))

        if not pending_jobs:
            print(f"[{m}] All trials already completed; skipping server launch.", flush=True)
            continue

        cfg = MODELS[m]
        log_path = log_dir / f"llama_{m}.log"
        print(f"\n=== Launching {cfg['label']} ({cfg['n_slots']} slots, {len(pending_jobs)} trials) ===", flush=True)
        proc = start_model_server(m, args.port, log_path)
        try:
            wait_server_ready(args.port)
            vram_mib = query_vram_mib()
            vram_map[m] = vram_mib
            print(f"[{m}] Server READY (VRAM={vram_mib} MiB). Executing trials with {cfg['n_slots']} parallel workers...", flush=True)

            # Group by (fam, sd, mode) so we log cleanly after each batch of K=5 reps!
            groups: dict[tuple[str, int, str], list[int]] = {}
            for fam, sd, mode, rep in pending_jobs:
                groups.setdefault((fam, sd, mode), []).append(rep)

            for (fam, sd, mode), reps in groups.items():
                t_batch = time.monotonic()
                batch_results: list[dict[str, Any]] = []
                with concurrent.futures.ThreadPoolExecutor(max_workers=cfg["n_slots"]) as pool:
                    futs = [
                        pool.submit(run_one_trial, args.port, m, fam, sd, mode, rep, args.max_tokens)
                        for rep in reps
                    ]
                    for fut in concurrent.futures.as_completed(futs):
                        res = fut.result()
                        batch_results.append(res)
                        trials.append(res)
                        done_keys.add((res["model"], res["family"], res["seed"], res["spec_mode"], res["rep"]))

                n_ok = sum(1 for r in batch_results if r["passed"])
                med_tok = sorted(r["completion_tokens"] for r in batch_results)[len(batch_results) // 2]
                truncs = sum(1 for r in batch_results if r["finish_reason"] == "length")
                print(
                    f"  [{m:14s}] {fam:26s} s={sd} {mode:9s} -> {n_ok}/{len(batch_results)} PASS "
                    f"(med_tok={med_tok}, trunc={truncs}, wall={time.monotonic() - t_batch:.1f}s)",
                    flush=True,
                )
                # Checkpoint after every group
                payload = {
                    "meta": {
                        "seeds": args.seeds,
                        "reps": args.reps,
                        "max_tokens": args.max_tokens,
                        "models": args.models,
                    },
                    "summary": summarize_results(trials, vram_map),
                    "trials": trials,
                }
                out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        finally:
            stop_server(proc)
            time.sleep(2.0)

    final_payload = {
        "meta": {
            "seeds": args.seeds,
            "reps": args.reps,
            "max_tokens": args.max_tokens,
            "models": args.models,
        },
        "summary": summarize_results(trials, vram_map),
        "trials": trials,
    }
    out_path.write_text(json.dumps(final_payload, indent=2) + "\n", encoding="utf-8")
    print("\n=== FINAL COMPETENCY MATRIX SUMMARY ===")
    print(json.dumps(final_payload["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
