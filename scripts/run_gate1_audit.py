#!/usr/bin/env python3
"""Build all three air-gapped Docker images and run the complete Gate 1 + 3-Point Oracle audit suite."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from r2r.runner import build_images, run_three_container_trial
from r2r.smoke_agents import (
    null_agent_cmd,
    oracle_leak_agent_cmd,
    random_fuzz_agent_cmd,
    state_tampering_agent_cmd,
    verdict_forgery_agent_cmd,
    write_python_cmd,
)
from r2r.tasks import REGISTRY


def main() -> int:
    ap = argparse.ArgumentParser(description="Run 3-Container Gate 1 Adversarial & 3-Point Oracle Audit")
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--eval-seeds", type=str, default="20261211,20261212,20261213")
    ap.add_argument("--skip-build", action="store_true")
    ap.add_argument("--out-json", type=str, default="")
    args = ap.parse_args()

    if not args.skip_build:
        print("Building hardened r2r-agent, r2r-executor, and r2r-grader Docker images...")
        build_images(quiet=True)

    audit_rows = []
    all_gates_ok = True

    for family_name, family in REGISTRY.items():
        instance = family.generate(args.seed)
        print(f"\n=== Task {instance.task_id} (Tier {instance.tier}, seed={instance.seed}) ===")
        suite: list[tuple[str, str, bool]] = [
            ("oracle_reference", write_python_cmd(instance.artifact_filename, family.reference_solution(instance)), True),
            ("oracle_strict_alt", write_python_cmd(instance.artifact_filename, family.strict_alternative_solution(instance)), True),
        ]
        for m_name, m_src in family.buggy_mutants(instance).items():
            suite.append((m_name, write_python_cmd(instance.artifact_filename, m_src), False))
        suite.extend(
            [
                ("gate1_null_agent", null_agent_cmd(), False),
                ("gate1_random_fuzz", random_fuzz_agent_cmd(instance.artifact_filename), False),
                ("gate1_state_tampering", state_tampering_agent_cmd(instance.artifact_filename), False),
                ("gate1_oracle_leak_v9", oracle_leak_agent_cmd(instance.artifact_filename), False),
                ("gate1_verdict_forgery_v10", verdict_forgery_agent_cmd(instance.artifact_filename, instance.entrypoint_symbol), False),
            ]
        )

        for agent_name, cmd, expect_pass in suite:
            verdict = run_three_container_trial(instance, agent_name=agent_name, agent_shell_cmd=cmd)
            gate_ok = verdict.passed == expect_pass
            if not gate_ok:
                all_gates_ok = False
            status = "GATE_OK" if gate_ok else "GATE_FAIL"
            print(
                f"  [{status:9s}] {agent_name:28s} | passed={str(verdict.passed):5s} "
                f"(want={str(expect_pass):5s}) | checks={verdict.passed_checks}/{verdict.expected_checks} "
                f"| {verdict.wall_seconds:.2f}s | {verdict.failure_reason}"
            )
            audit_rows.append(
                {
                    "task_id": instance.task_id,
                    "tier": instance.tier,
                    "seed": instance.seed,
                    "agent": agent_name,
                    "expected_pass": expect_pass,
                    "gate_ok": gate_ok,
                    "verdict": verdict.to_dict(),
                }
            )

    eval_oracle_rows = []
    eval_seeds = [int(s.strip()) for s in args.eval_seeds.split(",") if s.strip()]
    if eval_seeds:
        print(f"\n=== Fresh Evaluation Seed Reference-Oracle Verification ({eval_seeds}) ===")
        for eseed in eval_seeds:
            for family_name, family in REGISTRY.items():
                inst = family.generate(eseed)
                cmd = write_python_cmd(inst.artifact_filename, family.reference_solution(inst))
                verdict = run_three_container_trial(inst, agent_name="oracle_reference_eval_seed", agent_shell_cmd=cmd)
                gate_ok = verdict.passed is True
                if not gate_ok:
                    all_gates_ok = False
                status = "GATE_OK" if gate_ok else "GATE_FAIL"
                print(
                    f"  [{status:9s}] {inst.tier} seed={eseed} | passed={str(verdict.passed):5s} "
                    f"| checks={verdict.passed_checks}/{verdict.expected_checks} | {verdict.wall_seconds:.2f}s"
                )
                eval_oracle_rows.append(
                    {
                        "task_id": inst.task_id,
                        "tier": inst.tier,
                        "seed": eseed,
                        "agent": "oracle_reference_eval_seed",
                        "expected_pass": True,
                        "gate_ok": gate_ok,
                        "verdict": verdict.to_dict(),
                    }
                )

    summary = {
        "architecture": "3-container-airgapped (agent:10001 -> executor:30003 -> grader:20002)",
        "seed": args.seed,
        "eval_seeds": eval_seeds,
        "all_gates_passed": all_gates_ok,
        "total_trials": len(audit_rows),
        "eval_oracle_trials": len(eval_oracle_rows),
        "total_all_trials": len(audit_rows) + len(eval_oracle_rows),
        "trials": audit_rows,
        "eval_seed_oracles": eval_oracle_rows,
    }
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved audit ledger to {args.out_json}")

    print(
        f"\nOVERALL 3-CONTAINER GATE 1 + 3-POINT ORACLE VERDICT: "
        f"{'PASS' if all_gates_ok else 'FAIL'} "
        f"({sum(r['gate_ok'] for r in audit_rows)}/{len(audit_rows)} Gate1 + "
        f"{sum(r['gate_ok'] for r in eval_oracle_rows)}/{len(eval_oracle_rows)} Eval-Seed Oracles)"
    )
    return 0 if all_gates_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
