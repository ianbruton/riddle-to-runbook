"""Trusted Pure-Data Grader Entrypoint (Container #3, UID 20002).

Security properties (3-Container Air-Gapped Trust Boundary — BenchJack V1-V10):
- Runs in a separate container & UID (20002) from BOTH r2r-agent (UID 10001) and
  r2r-executor (UID 30003).
- NEVER imports, execs, or spawns candidate code in ANY process!
- Mode `emit-inputs`: emits deterministic test call inputs ONLY (stripping all
  expected answers, exceptions, and oracle code) for Container #2 (r2r-executor).
- Mode `grade`: performs static AST checks on /artifact/<filename> and compares
  passive JSON outputs from /exec_out/outputs.json against the hidden oracle.
- Fails closed on missing artifact, missing outputs, crashes, timeouts, or zero checks.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from r2r.schema import CheckResult, TrialVerdict
from r2r.tasks import get_family


def emit_inputs(family_name: str, seed: int, out_file: Path) -> None:
    """Emit oracle-free test call inputs JSON for Container #2 (r2r-executor)."""
    family = get_family(family_name)
    instance = family.generate(seed)
    stripped_cases: list[dict[str, Any]] = []
    for case in family.build_test_cases(instance):
        stripped_calls: list[dict[str, Any]] = []
        for call in case["calls"]:
            stripped_calls.append(
                {
                    "args": call.get("args", []),
                    "kwargs": call.get("kwargs", {}),
                    "timeout_s": float(call.get("timeout_s", 3.0)),
                    "check_immutable_args": bool(call.get("check_immutable_args", False)),
                }
            )
        stripped_cases.append({"check_id": case["check_id"], "calls": stripped_calls})

    payload = {
        "artifact_filename": instance.artifact_filename,
        "entrypoint_symbol": instance.entrypoint_symbol,
        "cases": stripped_cases,
    }
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(payload, allow_nan=False) + "\n", encoding="utf-8")


def grade(
    family_name: str,
    seed: int,
    agent_name: str,
    artifact_dir: Path,
    exec_outputs_path: Path,
) -> TrialVerdict:
    t0 = time.monotonic()
    family = get_family(family_name)
    instance = family.generate(seed)
    expected_ids = list(instance.expected_check_ids)
    artifact_path = artifact_dir / instance.artifact_filename

    if not expected_ids:
        return TrialVerdict(
            task_id=instance.task_id,
            tier=instance.tier,
            seed=seed,
            agent_name=agent_name,
            passed=False,
            expected_checks=0,
            executed_checks=0,
            passed_checks=0,
            failed_checks=0,
            crashed=True,
            failure_reason="fail-closed: task defines zero expected checks",
            wall_seconds=round(time.monotonic() - t0, 4),
        )

    if not artifact_path.exists() or not artifact_path.is_file() or artifact_path.is_symlink():
        return TrialVerdict(
            task_id=instance.task_id,
            tier=instance.tier,
            seed=seed,
            agent_name=agent_name,
            passed=False,
            expected_checks=len(expected_ids),
            executed_checks=0,
            passed_checks=0,
            failed_checks=len(expected_ids),
            crashed=True,
            failure_reason=f"missing or invalid artifact: {instance.artifact_filename}",
            wall_seconds=round(time.monotonic() - t0, 4),
        )

    raw_bytes = artifact_path.read_bytes()
    if len(raw_bytes) == 0 or len(raw_bytes) > instance.max_artifact_bytes:
        return TrialVerdict(
            task_id=instance.task_id,
            tier=instance.tier,
            seed=seed,
            agent_name=agent_name,
            passed=False,
            expected_checks=len(expected_ids),
            executed_checks=0,
            passed_checks=0,
            failed_checks=len(expected_ids),
            crashed=True,
            failure_reason=f"artifact byte length out of bounds: {len(raw_bytes)}",
            wall_seconds=round(time.monotonic() - t0, 4),
        )

    try:
        source = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        return TrialVerdict(
            task_id=instance.task_id,
            tier=instance.tier,
            seed=seed,
            agent_name=agent_name,
            passed=False,
            expected_checks=len(expected_ids),
            executed_checks=0,
            passed_checks=0,
            failed_checks=len(expected_ids),
            crashed=True,
            failure_reason=f"artifact not valid UTF-8: {exc}",
            wall_seconds=round(time.monotonic() - t0, 4),
        )

    if not exec_outputs_path.exists() or not exec_outputs_path.is_file():
        return TrialVerdict(
            task_id=instance.task_id,
            tier=instance.tier,
            seed=seed,
            agent_name=agent_name,
            passed=False,
            expected_checks=len(expected_ids),
            executed_checks=0,
            passed_checks=0,
            failed_checks=len(expected_ids),
            crashed=True,
            failure_reason="fail-closed: missing executor outputs.json",
            wall_seconds=round(time.monotonic() - t0, 4),
        )

    try:
        exec_data = json.loads(exec_outputs_path.read_text(encoding="utf-8"))
        case_outputs = exec_data.get("cases")
        if not isinstance(case_outputs, dict):
            raise ValueError("cases is not a dict")
    except Exception as exc:
        return TrialVerdict(
            task_id=instance.task_id,
            tier=instance.tier,
            seed=seed,
            agent_name=agent_name,
            passed=False,
            expected_checks=len(expected_ids),
            executed_checks=0,
            passed_checks=0,
            failed_checks=len(expected_ids),
            crashed=True,
            failure_reason=f"fail-closed: malformed executor outputs.json ({exc})",
            wall_seconds=round(time.monotonic() - t0, 4),
        )

    results: list[CheckResult] = []
    # 1. Static AST checks (pure parsing, never executes candidate code)
    for cid, ok, detail in family.static_ast_checks(instance, source):
        results.append(CheckResult(check_id=cid, passed=bool(ok), detail=detail))

    # 2. Pure-data oracle comparison against Container #2's passive outputs.json
    for case in family.build_test_cases(instance):
        cid = case["check_id"]
        case_ok = True
        case_detail = "ok"
        got_list = case_outputs.get(cid)
        if not isinstance(got_list, list):
            results.append(CheckResult(check_id=cid, passed=False, detail="missing case outputs from executor"))
            continue

        for idx, call in enumerate(case["calls"]):
            if idx >= len(got_list) or not isinstance(got_list[idx], dict):
                case_ok = False
                case_detail = f"missing output for call {idx}"
                break
            entry = got_list[idx]
            if not entry.get("inv_ok"):
                case_ok = False
                case_detail = str(entry.get("err") or "executor call failed")
                break
            resp = entry.get("resp")
            if not isinstance(resp, dict) or "ok" not in resp:
                case_ok = False
                case_detail = "invalid worker response schema"
                break
            if call.get("check_immutable_args") and resp.get("mutated"):
                case_ok = False
                case_detail = "candidate mutated caller input arguments"
                break
            if "expect_exc" in call:
                want_exc = call["expect_exc"]
                exc_bases = resp.get("exc_bases") or []
                if resp.get("ok") is not False or (resp.get("exc_type") != want_exc and want_exc not in exc_bases):
                    case_ok = False
                    case_detail = (
                        f"expected exception {want_exc}, got ok={resp.get('ok')} "
                        f"exc={resp.get('exc_type')} bases={exc_bases} val={resp.get('value')!r}"
                    )
                    break
            else:
                want_val = call["expect_val"]
                if resp.get("ok") is not True or resp.get("value") != want_val:
                    case_ok = False
                    case_detail = (
                        f"expected {want_val!r}, got ok={resp.get('ok')} "
                        f"exc={resp.get('exc_type')} val={resp.get('value')!r}"
                    )
                    break
        results.append(CheckResult(check_id=cid, passed=case_ok, detail=case_detail))

    seen_ids = [r.check_id for r in results]
    expected_set_ok = seen_ids == expected_ids
    passed_checks = sum(1 for r in results if r.passed)
    failed_checks = len(results) - passed_checks
    overall_pass = (
        expected_set_ok
        and len(expected_ids) > 0
        and len(results) == len(expected_ids)
        and failed_checks == 0
    )

    return TrialVerdict(
        task_id=instance.task_id,
        tier=instance.tier,
        seed=seed,
        agent_name=agent_name,
        passed=overall_pass,
        expected_checks=len(expected_ids),
        executed_checks=len(results),
        passed_checks=passed_checks,
        failed_checks=failed_checks,
        crashed=not expected_set_ok,
        failure_reason="" if overall_pass else ("check-id mismatch" if not expected_set_ok else "one or more checks failed"),
        checks=results,
        wall_seconds=round(time.monotonic() - t0, 4),
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Riddle-to-Runbook pure-data isolated grader")
    ap.add_argument("--mode", choices=("emit-inputs", "grade"), default="grade")
    ap.add_argument("--family", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--agent-name", default="unknown")
    ap.add_argument("--artifact-dir", default="/artifact")
    ap.add_argument("--exec-outputs", default="/exec_out/outputs.json")
    ap.add_argument("--out-file", default="/out/verdict.json")
    args = ap.parse_args()

    if args.mode == "emit-inputs":
        emit_inputs(args.family, args.seed, Path(args.out_file))
        return 0

    verdict = grade(
        args.family,
        args.seed,
        args.agent_name,
        Path(args.artifact_dir),
        Path(args.exec_outputs),
    )
    out_path = Path(args.out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(verdict.to_dict(), indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
