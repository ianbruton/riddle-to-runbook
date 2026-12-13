#!/usr/bin/env python3
"""Paper #3 Thinking-Budget Recovery & Loop-vs-Deliberation Sweep (`max_tokens=32768`).

Directly answers Reviewer #2's core question:
  When `thinking=ON` at `max_tokens=8192` hits 100% truncation on R1/R2/R3, is the model
  trapped in a verbatim reasoning doom loop, OR does raising the budget to `32,768` tokens
  recover accuracy (and unlock R3 tasks that `thinking=OFF` cannot solve)?

Runs single-slot `-np 1 -c 40960` (`max_tokens=32768`) across all 3 models on STE100
R1, R2, and R3 (fresh held-out seed 20261211 x K=3 stochastic replicates = 9 trials/model,
27 total trials), logging:
  - Exact two-container Gate-1 verdict (`passed`, `passed_checks/expected_checks`)
  - Exact `completion_tokens`, `reasoning_chars`, `finish_reason`, `llm_seconds`
  - Trailing 160-word 12-gram diversity & max repeat count (Paper #1 Eq. 1!) to classify
    every failure cleanly as `VERBATIM_DOOM_LOOP` vs `LONG_NONLOOPING_DELIBERATION` vs `LOGIC_ERROR`.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from r2r.runner import run_two_container_trial
from r2r.smoke_agents import write_python_cmd
from r2r.tasks import REGISTRY
from scripts.run_competency_matrix import (
    MODELS,
    SYSTEM_PROMPT,
    extract_python_source,
    query_vram_mib,
    stop_server,
    wait_server_ready,
)


def classify_reasoning_loop(reasoning_text: str) -> dict[str, Any]:
    """Apply Paper #1 Eq. 1 diversity-gated 12-gram check on trailing 160 words."""
    words = (reasoning_text or "").split()
    tail = words[-160:] if len(words) > 160 else words
    if len(tail) < 24:
        return {"word_count": len(words), "max_12gram_rep": 0, "diversity_12gram": 1.0, "is_doom_loop": False}
    grams = [tuple(tail[i : i + 12]) for i in range(len(tail) - 11)]
    counts = Counter(grams)
    max_rep = max(counts.values())
    div = len(counts) / len(grams)
    return {
        "word_count": len(words),
        "max_12gram_rep": max_rep,
        "diversity_12gram": round(div, 4),
        "is_doom_loop": bool(max_rep >= 4 and div < 0.45),
    }


def start_1slot_40k(model_key: str, port: int, log_path: Path) -> subprocess.Popen[bytes]:
    cfg = MODELS[model_key]
    cmd = [
        str(cfg["server"]),
        "-m", str(cfg["model"]),
        "--host", "127.0.0.1",
        "--port", str(port),
        "--alias", model_key,
        "-np", "1",
        "-ngl", "99",
        "-fa", "on",
        "-c", "40960",
        "--jinja",
        "-ctk", "q8_0",
        "-ctv", "q8_0",
        *cfg["extra_args"],
    ]
    lf = open(log_path, "wb")
    return subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)


def call_llm_32k(
    port: int,
    model_key: str,
    prompt: str,
    call_seed: int,
    max_tokens: int = 32768,
    timeout_s: int = 900,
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
        **MODELS[model_key]["sampling"],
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


def main() -> int:
    ap = argparse.ArgumentParser(description="Paper #3 32K Thinking-Budget Recovery Sweep")
    ap.add_argument("--models", nargs="+", default=["bonsai-2.5-27b", "qwen3.8-27b-q4", "qwen4-35b-a3b"])
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--port", type=int, default=18095)
    ap.add_argument("--out-json", type=str, default=str(REPO_ROOT / "results_thinking_32k_recovery.json"))
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    out_path = Path(args.out_json)
    trials: list[dict[str, Any]] = []
    vram_map: dict[str, int] = {}
    if args.resume and out_path.exists():
        prev = json.loads(out_path.read_text(encoding="utf-8"))
        trials = list(prev.get("trials") or [])
        vram_map = dict(prev.get("vram_mib") or {})
        print(f"Resumed {len(trials)} completed 32K recovery trials from {out_path}", flush=True)

    done_keys = {(t["model"], t["family"], t["seed"], t["rep"]) for t in trials}
    families = ["r1_ledger_runbook", "r2_incident_forensics", "r3_modular_knapsack_riddle"]
    log_dir = REPO_ROOT / "logs"
    log_dir.mkdir(exist_ok=True)

    for m in args.models:
        pending = [
            (fam, rep)
            for fam in families
            for rep in range(args.reps)
            if (m, fam, args.seed, rep) not in done_keys
        ]
        if not pending:
            print(f"[{m}] Already complete.", flush=True)
            continue

        print(f"\n=== Launching {MODELS[m]['label']} [1-slot 40K ctx, max_tokens={args.max_tokens}] ===", flush=True)
        proc = start_1slot_40k(m, args.port, log_dir / f"llama_{m}_32k.log")
        try:
            wait_server_ready(args.port)
            vram_map[m] = query_vram_mib()
            print(f"[{m}] READY (VRAM={vram_map[m]} MiB).", flush=True)

            for fam, rep in pending:
                family = REGISTRY[fam]
                inst = family.generate(args.seed)
                call_seed = args.seed * 100 + rep * 17 + 9000
                llm = call_llm_32k(args.port, m, inst.prompt_ste100, call_seed, max_tokens=args.max_tokens)
                src = extract_python_source(llm["content"])
                cmd = "true" if not src else write_python_cmd(inst.artifact_filename, src)
                verdict = run_two_container_trial(inst, agent_name=f"{m}_32k_r{rep}", agent_shell_cmd=cmd)
                loop_info = classify_reasoning_loop(llm["reasoning_content"] or llm["content"])

                rec = {
                    "model": m,
                    "family": fam,
                    "tier": inst.tier,
                    "seed": args.seed,
                    "rep": rep,
                    "max_tokens": args.max_tokens,
                    "passed": verdict.passed,
                    "passed_checks": verdict.passed_checks,
                    "expected_checks": verdict.expected_checks,
                    "failed_check_ids": [c.check_id for c in verdict.checks if not c.passed],
                    "finish_reason": llm["finish_reason"],
                    "prompt_tokens": llm["prompt_tokens"],
                    "completion_tokens": llm["completion_tokens"],
                    "llm_seconds": llm["llm_seconds"],
                    "extracted_bytes": len(src.encode("utf-8")),
                    "loop_telemetry": loop_info,
                    "llm_error": llm["error"],
                }
                trials.append(rec)
                done_keys.add((m, fam, args.seed, rep))
                print(
                    f"  [{m:14s} 32K] {inst.tier} r={rep} -> {'PASS' if rec['passed'] else 'FAIL'} "
                    f"({rec['passed_checks']}/{rec['expected_checks']}) tok={rec['completion_tokens']} "
                    f"fin={rec['finish_reason']} doom={loop_info['is_doom_loop']} "
                    f"div={loop_info['diversity_12gram']} wall={rec['llm_seconds']:.1f}s",
                    flush=True,
                )
                out_path.write_text(
                    json.dumps({"vram_mib": vram_map, "max_tokens": args.max_tokens, "trials": trials}, indent=2) + "\n",
                    encoding="utf-8",
                )
        finally:
            stop_server(proc)
            time.sleep(2.0)

    print("\n=== 32K THINKING RECOVERY SUMMARY ===")
    for m in args.models:
        for tier in ("R1", "R2", "R3"):
            sub = [t for t in trials if t["model"] == m and t["tier"] == tier]
            if not sub:
                continue
            ok = sum(1 for t in sub if t["passed"])
            tr = sum(1 for t in sub if t["finish_reason"] == "length")
            dl = sum(1 for t in sub if t["loop_telemetry"]["is_doom_loop"])
            med_tok = sorted(t["completion_tokens"] for t in sub)[len(sub) // 2]
            print(f"  {m:15s} {tier}: {ok}/{len(sub)} PASS | trunc={tr} | doom_loop={dl} | med_tok={med_tok}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
