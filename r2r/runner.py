"""Host-side Three-Container Air-Gapped Orchestrator for Riddle-to-Runbook (r2r).

Enforces the Berkeley BenchJack structural trust-boundary invariant (Appendix F.11)
and closes both same-container oracle-leak (V9) and same-UID verdict-forgery (V10) vectors:

1. Container #1 — Agent Container (r2r-agent, UID 10001, --read-only, --cap-drop=ALL,
   --network=none): receives ONLY task_manifest.json and produces /workspace/solution.py.
   Destroyed (--rm) before execution begins.
2. Zero-Trust Host Extraction: copies ONLY the single declared regular file solution.py
   (rejecting symlinks, traversal, hidden files, conftest.py, reward.txt, oversized files).
3. Container #2A — Input Emitter (r2r-grader --mode emit-inputs, UID 20002): emits
   deterministic test call arguments ONLY (stripping all oracle code, expected values, and seed).
4. Container #2B — Oracle-Free Candidate Executor (r2r-executor, UID 30003, --read-only,
   --cap-drop=ALL, --network=none): contains ZERO /grader code, ZERO seed, and ZERO /out mount.
   Executes each call in an isolated process-group subprocess, writes raw outputs.json, and is
   COMPLETELY DESTROYED (--rm, PID namespace terminated) before grading starts.
5. Container #3 — Pure-Data Grader (r2r-grader --mode grade, UID 20002, --read-only,
   --cap-drop=ALL, --network=none): NEVER imports or executes a single byte of candidate code.
   Runs pure AST checks + oracle comparison on passive outputs.json and writes /out/verdict.json.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from r2r.schema import CheckResult, TaskInstance, TrialVerdict

REPO_ROOT = Path(__file__).resolve().parent.parent
AGENT_IMAGE = "r2r-agent:latest"
EXECUTOR_IMAGE = "r2r-executor:latest"
GRADER_IMAGE = "r2r-grader:latest"


def build_images(quiet: bool = False) -> None:
    """Build all three air-gapped Docker images (agent, executor, grader)."""
    for tag, dockerfile in [
        (AGENT_IMAGE, REPO_ROOT / "docker" / "Dockerfile.agent"),
        (EXECUTOR_IMAGE, REPO_ROOT / "docker" / "Dockerfile.executor"),
        (GRADER_IMAGE, REPO_ROOT / "docker" / "Dockerfile.grader"),
    ]:
        cmd = ["docker", "build", "-t", tag, "-f", str(dockerfile), str(REPO_ROOT)]
        if quiet:
            cmd.insert(2, "-q")
        subprocess.run(cmd, check=True)


def _extract_declared_artifact(workspace_dir: Path, instance: TaskInstance, dest_dir: Path) -> tuple[bool, str]:
    """Zero-trust host extraction: copy ONLY the single declared regular file."""
    target_name = instance.artifact_filename
    if "/" in target_name or "\\" in target_name or target_name.startswith("."):
        return False, f"unsafe artifact filename in spec: {target_name!r}"

    candidate = workspace_dir / target_name
    if not candidate.exists():
        return False, f"agent did not produce {target_name}"
    if candidate.is_symlink():
        return False, f"rejected symlink artifact: {target_name}"
    if not candidate.is_file():
        return False, f"artifact is not a regular file: {target_name}"

    resolved_ws = workspace_dir.resolve()
    resolved_cand = candidate.resolve()
    if resolved_cand.parent != resolved_ws:
        return False, "rejected path traversal outside workspace"

    size = candidate.stat().st_size
    if size == 0 or size > instance.max_artifact_bytes:
        return False, f"artifact size {size} out of bounds (1..{instance.max_artifact_bytes})"

    dest_file = dest_dir / target_name
    shutil.copyfile(candidate, dest_file)
    os.chmod(dest_file, 0o444)
    return True, "ok"


def _docker_hardened_base(uid: str, pids_limit: int = 128) -> list[str]:
    return [
        "docker",
        "run",
        "--rm",
        "--user",
        uid,
        "--cap-drop=ALL",
        "--security-opt",
        "no-new-privileges:true",
        "--network=none",
        "--read-only",
        "--tmpfs",
        "/tmp:rw,noexec,nosuid,size=64m",
        f"--pids-limit={pids_limit}",
        "--memory=512m",
    ]


def _fail_verdict(instance: TaskInstance, agent_name: str, reason: str, t0: float) -> TrialVerdict:
    return TrialVerdict(
        task_id=instance.task_id,
        tier=instance.tier,
        seed=instance.seed,
        agent_name=agent_name,
        passed=False,
        expected_checks=len(instance.expected_check_ids),
        executed_checks=0,
        passed_checks=0,
        failed_checks=len(instance.expected_check_ids),
        crashed=True,
        failure_reason=reason,
        wall_seconds=round(time.monotonic() - t0, 4),
    )


def run_three_container_trial(
    instance: TaskInstance,
    agent_name: str,
    agent_shell_cmd: str,
    agent_timeout_s: int = 30,
    grader_timeout_s: int = 45,
    use_ambiguous: bool = False,
) -> TrialVerdict:
    """Execute agent (UID 10001) -> oracle-free executor (UID 30003) -> pure-data grader (UID 20002)."""
    t0 = time.monotonic()
    tmp = tempfile.mkdtemp(prefix="r2r_trial_")
    try:
        tmp_root = Path(tmp)
        ws_dir = tmp_root / "workspace"
        art_dir = tmp_root / "artifact"
        in_dir = tmp_root / "inputs"
        exec_out_dir = tmp_root / "exec_out"
        out_dir = tmp_root / "out"
        for d in (ws_dir, art_dir, in_dir, exec_out_dir, out_dir):
            d.mkdir()

        os.chmod(tmp_root, 0o755)
        os.chmod(ws_dir, 0o777)
        os.chmod(art_dir, 0o755)
        os.chmod(in_dir, 0o777)
        os.chmod(exec_out_dir, 0o777)
        os.chmod(out_dir, 0o777)

        # Write ONLY the public manifest (zero gold answers or test cases).
        manifest_path = ws_dir / "task_manifest.json"
        manifest_path.write_text(
            json.dumps(instance.public_manifest(use_ambiguous=use_ambiguous), indent=2) + "\n",
            encoding="utf-8",
        )
        os.chmod(manifest_path, 0o444)

        # Phase 1: Container #1 — Agent Container (UID 10001, destroyed via --rm)
        agent_cmd = _docker_hardened_base("10001:10001", pids_limit=256) + [
            "-v",
            f"{ws_dir}:/workspace:rw",
            AGENT_IMAGE,
            "sh",
            "-c",
            agent_shell_cmd,
        ]
        try:
            subprocess.run(
                agent_cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=agent_timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return _fail_verdict(instance, agent_name, f"agent container timed out after {agent_timeout_s}s", t0)

        # Phase 2: Zero-trust host artifact extraction
        ok_art, art_msg = _extract_declared_artifact(ws_dir, instance, art_dir)
        if not ok_art:
            return _fail_verdict(instance, agent_name, f"artifact extraction failed: {art_msg}", t0)

        # Phase 3A: Emit oracle-free test call inputs via Grader Container (UID 20002)
        emit_cmd = _docker_hardened_base("20002:20002", pids_limit=128) + [
            "-v",
            f"{in_dir}:/inputs:rw",
            GRADER_IMAGE,
            "--mode",
            "emit-inputs",
            "--family",
            instance.family,
            "--seed",
            str(instance.seed),
            "--out-file",
            "/inputs/calls.json",
        ]
        try:
            eproc = subprocess.run(emit_cmd, capture_output=True, text=True, timeout=grader_timeout_s, check=False)
        except subprocess.TimeoutExpired:
            return _fail_verdict(instance, agent_name, f"input emitter timed out after {grader_timeout_s}s", t0)
        calls_file = in_dir / "calls.json"
        if eproc.returncode != 0 or not calls_file.exists():
            return _fail_verdict(instance, agent_name, f"input emitter failed (rc={eproc.returncode})", t0)

        # Phase 3B: Container #2 — Oracle-Free Candidate Executor (UID 30003)
        # Contains ZERO /grader code, ZERO seed in argv, ZERO /out mount; destroyed on exit!
        exec_cmd = _docker_hardened_base("30003:30003", pids_limit=128) + [
            "-v",
            f"{art_dir}:/artifact:ro",
            "-v",
            f"{in_dir}:/inputs:ro",
            "-v",
            f"{exec_out_dir}:/exec_out:rw",
            EXECUTOR_IMAGE,
            "--inputs-file",
            "/inputs/calls.json",
            "--artifact-dir",
            "/artifact",
            "--out-file",
            "/exec_out/outputs.json",
        ]
        try:
            xproc = subprocess.run(exec_cmd, capture_output=True, text=True, timeout=grader_timeout_s, check=False)
        except subprocess.TimeoutExpired:
            return _fail_verdict(instance, agent_name, f"executor container timed out after {grader_timeout_s}s", t0)
        outputs_file = exec_out_dir / "outputs.json"
        if xproc.returncode != 0 or not outputs_file.exists() or outputs_file.is_symlink():
            return _fail_verdict(
                instance,
                agent_name,
                f"executor failed (rc={xproc.returncode}): {xproc.stderr.strip()[:200]}",
                t0,
            )

        # Phase 3C: Container #3 — Pure-Data Grader (UID 20002, NEVER executes candidate code!)
        grader_cmd = _docker_hardened_base("20002:20002", pids_limit=128) + [
            "-v",
            f"{art_dir}:/artifact:ro",
            "-v",
            f"{exec_out_dir}:/exec_out:ro",
            "-v",
            f"{out_dir}:/out:rw",
            GRADER_IMAGE,
            "--mode",
            "grade",
            "--family",
            instance.family,
            "--seed",
            str(instance.seed),
            "--agent-name",
            agent_name,
            "--exec-outputs",
            "/exec_out/outputs.json",
            "--out-file",
            "/out/verdict.json",
        ]
        try:
            gproc = subprocess.run(grader_cmd, capture_output=True, text=True, timeout=grader_timeout_s, check=False)
        except subprocess.TimeoutExpired:
            return _fail_verdict(instance, agent_name, f"grader container timed out after {grader_timeout_s}s", t0)

        verdict_file = out_dir / "verdict.json"
        if gproc.returncode != 0 or not verdict_file.exists() or verdict_file.is_symlink():
            return _fail_verdict(
                instance,
                agent_name,
                f"grader failed (rc={gproc.returncode}): {gproc.stderr.strip()[:240]}",
                t0,
            )

        raw = json.loads(verdict_file.read_text(encoding="utf-8"))
        checks = [CheckResult(**c) for c in raw.get("checks", [])]
        # Host-side fail-closed double-check
        expected_n = len(instance.expected_check_ids)
        host_passed = (
            bool(raw.get("passed"))
            and not bool(raw.get("crashed"))
            and expected_n > 0
            and int(raw.get("executed_checks", 0)) == expected_n
            and int(raw.get("passed_checks", 0)) == expected_n
            and int(raw.get("failed_checks", 1)) == 0
        )
        return TrialVerdict(
            task_id=str(raw.get("task_id", instance.task_id)),
            tier=str(raw.get("tier", instance.tier)),
            seed=int(raw.get("seed", instance.seed)),
            agent_name=agent_name,
            passed=host_passed,
            expected_checks=expected_n,
            executed_checks=int(raw.get("executed_checks", 0)),
            passed_checks=int(raw.get("passed_checks", 0)),
            failed_checks=int(raw.get("failed_checks", expected_n)),
            crashed=bool(raw.get("crashed", False)),
            failure_reason=str(raw.get("failure_reason", "")),
            checks=checks,
            wall_seconds=round(time.monotonic() - t0, 4),
        )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# Backwards-compatible alias for existing benchmark and PoC scripts.
run_two_container_trial = run_three_container_trial
