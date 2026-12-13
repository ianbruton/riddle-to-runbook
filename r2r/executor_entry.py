"""Oracle-free isolated candidate executor (Container #2, UID 30003).

Security invariants:
- This container image contains ZERO oracle code, ZERO reference solutions, and ZERO expected answers.
- Never receives the PRNG seed or task family name in argv or env.
- Never mounts /out or verdict.json; destroyed via `docker run --rm` (PID namespace terminated)
  before Container #3 (r2r-grader, UID 20002) starts pure-data grading.
- Runs each candidate call in a fresh isolated subprocess (`python3 -I -B`) in its own process group
  (`start_new_session=True`), killing the entire process group on completion or timeout.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

_WORKER_SCRIPT = r"""
import copy
import importlib.util
import json
import os
import sys

req = json.loads(sys.stdin.read())
sys.stdin.close()

artifact_path = req["artifact_path"]
symbol = req["symbol"]
args = req["args"]
kwargs = req["kwargs"]
result_fd = int(req["result_fd"])
check_immutable = bool(req.get("check_immutable_args", False))

_BUILTIN_EXC_TYPES = (
    ("TypeError", TypeError),
    ("ValueError", ValueError),
    ("KeyError", KeyError),
    ("IndexError", IndexError),
    ("RuntimeError", RuntimeError),
    ("ZeroDivisionError", ZeroDivisionError),
)

payload = {
    "ok": False,
    "value": None,
    "exc_type": None,
    "exc_bases": [],
    "exc_msg": None,
    "mutated": False,
}
try:
    before = copy.deepcopy((args, kwargs)) if check_immutable else None
    spec = importlib.util.spec_from_file_location("r2r_candidate_mod", artifact_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Unable to load candidate module")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    fn = getattr(mod, symbol)
    val = fn(*args, **kwargs)
    if check_immutable:
        payload["mutated"] = (args, kwargs) != before
    payload["ok"] = True
    payload["value"] = val
except Exception as exc:
    payload["ok"] = False
    payload["exc_type"] = type(exc).__name__
    payload["exc_bases"] = [name for name, cls in _BUILTIN_EXC_TYPES if isinstance(exc, cls)]
    payload["exc_msg"] = str(exc)[:300]

encoded = json.dumps(payload, allow_nan=False).encode("utf-8")
os.write(result_fd, encoded)
os.close(result_fd)
"""


def _kill_pg(proc: subprocess.Popen[bytes] | None) -> None:
    if proc is not None:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            try:
                proc.kill()
            except OSError:
                pass
        try:
            proc.wait(timeout=2.0)
        except Exception:
            pass
    # As PID 1 inside r2r-executor, SIGKILL(-1) terminates any setsid-detached grandchildren
    # owned by UID 30003 before outputs.json is written, while sparing PID 1 itself.
    if os.getpid() == 1:
        try:
            os.kill(-1, signal.SIGKILL)
        except OSError:
            pass


def _invoke_once(
    artifact_path: Path,
    symbol: str,
    args: list[Any],
    kwargs: dict[str, Any],
    timeout_s: float,
    check_immutable_args: bool,
) -> dict[str, Any]:
    r_fd, w_fd = os.pipe()
    os.set_inheritable(w_fd, True)
    req = json.dumps(
        {
            "artifact_path": str(artifact_path),
            "symbol": symbol,
            "args": args,
            "kwargs": kwargs,
            "result_fd": w_fd,
            "check_immutable_args": check_immutable_args,
        },
        allow_nan=False,
    )
    proc: subprocess.Popen[bytes] | None = None
    try:
        proc = subprocess.Popen(
            [sys.executable, "-I", "-B", "-c", _WORKER_SCRIPT],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            pass_fds=(w_fd,),
            close_fds=True,
            start_new_session=True,
            cwd="/tmp",
            env={"PATH": "/usr/bin:/bin", "HOME": "/tmp", "PYTHONDONTWRITEBYTECODE": "1"},
        )
        os.close(w_fd)
        w_fd = -1
        assert proc.stdin is not None
        proc.stdin.write(req.encode("utf-8"))
        proc.stdin.close()

        chunks: list[bytes] = []
        deadline = time.monotonic() + timeout_s
        proc.wait(timeout=max(0.1, deadline - time.monotonic()))
        _kill_pg(proc)
        while True:
            chunk = os.read(r_fd, 65536)
            if not chunk:
                break
            chunks.append(chunk)
            if sum(len(c) for c in chunks) > 1_048_576:
                return {"inv_ok": False, "resp": {}, "err": "candidate output exceeded 1 MiB limit"}
    except subprocess.TimeoutExpired:
        _kill_pg(proc)
        return {"inv_ok": False, "resp": {}, "err": f"timeout after {timeout_s}s"}
    except Exception as exc:
        _kill_pg(proc)
        return {"inv_ok": False, "resp": {}, "err": f"worker error: {type(exc).__name__}: {exc}"}
    finally:
        if w_fd >= 0:
            os.close(w_fd)
        os.close(r_fd)

    raw = b"".join(chunks)
    if not raw:
        rc = proc.returncode if proc else "unknown"
        return {"inv_ok": False, "resp": {}, "err": f"fail-closed: empty result pipe (child exit={rc})"}
    try:
        data = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        return {"inv_ok": False, "resp": {}, "err": f"fail-closed: malformed worker JSON ({exc})"}
    if not isinstance(data, dict) or "ok" not in data:
        return {"inv_ok": False, "resp": {}, "err": "fail-closed: invalid worker response schema"}
    return {"inv_ok": True, "resp": data, "err": ""}


def main() -> int:
    ap = argparse.ArgumentParser(description="Oracle-free candidate executor (UID 30003)")
    ap.add_argument("--inputs-file", default="/inputs/calls.json")
    ap.add_argument("--artifact-dir", default="/artifact")
    ap.add_argument("--out-file", default="/exec_out/outputs.json")
    args = ap.parse_args()

    spec = json.loads(Path(args.inputs_file).read_text(encoding="utf-8"))
    artifact_path = Path(args.artifact_dir) / spec["artifact_filename"]
    symbol = spec["entrypoint_symbol"]

    outputs: dict[str, list[dict[str, Any]]] = {}
    for case in spec["cases"]:
        cid = case["check_id"]
        case_out: list[dict[str, Any]] = []
        for call in case["calls"]:
            res = _invoke_once(
                artifact_path=artifact_path,
                symbol=symbol,
                args=call.get("args", []),
                kwargs=call.get("kwargs", {}),
                timeout_s=float(call.get("timeout_s", 3.0)),
                check_immutable_args=bool(call.get("check_immutable_args", False)),
            )
            case_out.append(res)
            if not res["inv_ok"]:
                break
        outputs[cid] = case_out

    out_path = Path(args.out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"cases": outputs}, allow_nan=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
