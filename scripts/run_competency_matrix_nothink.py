#!/usr/bin/env python3
"""Paper #3 Symmetric Thinking-OFF Arm (RTX 3090).

Runs the EXACT same 315 trials (3 models x R0-R3 STE100 + R0-R2 Ambiguous x 3 seeds x 5 reps)
with official non-thinking sampling (`chat_template_kwargs: {"enable_thinking": false}`,
`temperature=0.7, top_p=0.80, top_k=20, min_p=0.0, presence_penalty=1.5`) so Paper #3 has a
100% symmetric Thinking-ON vs. Thinking-OFF Competency Matrix (630 total two-container trials).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import time
import urllib.request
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
    start_model_server,
    stop_server,
    summarize_results,
    wait_server_ready,
)

NON_THINKING_SAMPLING: dict[str, Any] = {
    "temperature": 0.7,
    "top_p": 0.80,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 1.5,
    "chat_template_kwargs": {"enable_thinking": False},
}


def call_llm_nothink(
    port: int,
    model_key: str,
    prompt: str,
    call_seed: int,
    max_tokens: int = 4096,
    timeout_s: int = 180,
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
        **NON_THINKING_SAMPLING,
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


def run_one_trial_nothink(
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

    llm_res = call_llm_nothink(
        port=port,
        model_key=model_key,
        prompt=prompt,
        call_seed=call_seed,
        max_tokens=max_tokens,
    )
    src = extract_python_source(llm_res["content"])
    cmd = "true" if not src else write_python_cmd(instance.artifact_filename, src)

    verdict = run_two_container_trial(
        instance,
        agent_name=f"{model_key}_nothink_{spec_mode}_r{rep_idx}",
        agent_shell_cmd=cmd,
        use_ambiguous=use_ambig,
    )
    return {
        "model": model_key,
        "thinking_mode": "off",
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


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Paper #3 Symmetric Thinking-OFF Matrix")
    ap.add_argument("--models", nargs="+", default=["bonsai-2.5-27b", "qwen3.8-27b-q4", "qwen4-35b-a3b"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[20261211, 20261212, 20261213])
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--port", type=int, default=18094)
    ap.add_argument("--out-json", type=str, default=str(REPO_ROOT / "results_competency_matrix_nothink.json"))
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    out_path = Path(args.out_json)
    trials: list[dict[str, Any]] = []
    vram_map: dict[str, int] = {}
    if args.resume and out_path.exists():
        prev = json.loads(out_path.read_text(encoding="utf-8"))
        trials = list(prev.get("trials") or [])
        vram_map = dict(prev.get("summary", {}).get("vram_mib") or {})
        print(f"Resumed {len(trials)} completed trials from {out_path}", flush=True)

    done_keys = {(t["model"], t["family"], t["seed"], t["spec_mode"], t["rep"]) for t in trials}
    family_list = [
        ("r0_port_normalizer", True),
        ("r1_ledger_runbook", True),
        ("r2_incident_forensics", True),
        ("r3_modular_knapsack_riddle", False),
    ]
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
            print(f"[{m}] All thinking=OFF trials completed.", flush=True)
            continue

        cfg = MODELS[m]
        log_path = log_dir / f"llama_{m}_nothink.log"
        print(f"\n=== Launching {cfg['label']} [THINKING=OFF] ({cfg['n_slots']} slots, {len(pending_jobs)} trials) ===", flush=True)
        proc = start_model_server(m, args.port, log_path)
        try:
            wait_server_ready(args.port)
            vram_mib = query_vram_mib()
            vram_map[m] = vram_mib
            print(f"[{m}] Server READY (VRAM={vram_mib} MiB).", flush=True)

            groups: dict[tuple[str, int, str], list[int]] = {}
            for fam, sd, mode, rep in pending_jobs:
                groups.setdefault((fam, sd, mode), []).append(rep)

            for (fam, sd, mode), reps in groups.items():
                t_batch = time.monotonic()
                batch_results: list[dict[str, Any]] = []
                with concurrent.futures.ThreadPoolExecutor(max_workers=cfg["n_slots"]) as pool:
                    futs = [
                        pool.submit(run_one_trial_nothink, args.port, m, fam, sd, mode, rep, args.max_tokens)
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
                    f"  [{m:14s} OFF] {fam:26s} s={sd} {mode:9s} -> {n_ok}/{len(batch_results)} PASS "
                    f"(med_tok={med_tok}, trunc={truncs}, wall={time.monotonic() - t_batch:.1f}s)",
                    flush=True,
                )
                payload = {
                    "meta": {
                        "thinking_mode": "off",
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

    print("\n=== FINAL THINKING=OFF MATRIX SUMMARY ===")
    print(json.dumps(summarize_results(trials, vram_map), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
