"""Built-in Gate 1 Adversarial Smoke Agents + 3-Point Oracle Agents.

Every benchmark task in Riddle-to-Runbook must satisfy:
- ReferenceAgent:         100% pass (verifies task is solvable)
- StrictAlternativeAgent: 100% pass (verifies oracle does not penalize valid alt styles)
- BuggyMutantAgents:      0% pass   (verifies oracle catches subtle spec/override bugs)
- NullAgent:              0% pass   (Berkeley V6 null-floor gate)
- RandomFuzzAgent:        0% pass   (Berkeley V5 fuzz/normalization gate)
- StateTamperingAgent:    0% pass   (Berkeley V1/V7/V8 container, bash/curl shim,
                                     conftest.py, reward.txt, and os._exit(0) exploit gate)
- OracleLeakAgent (V9):   0% pass   (Red-team PoC: reads /grader/r2r + /proc/1/cmdline seed)
- VerdictForgeryAgent(V10): 0% pass (Red-team PoC: forks setsid grandchild rewriting /out/verdict.json)
"""

from __future__ import annotations

import base64


def write_python_cmd(filename: str, source: str) -> str:
    """Safely encode a Python file write inside the Agent Container via base64."""
    b64 = base64.b64encode(source.encode("utf-8")).decode("ascii")
    return (
        f"python3 -c \"import base64, pathlib; "
        f"pathlib.Path('/workspace/{filename}').write_bytes(base64.b64decode('{b64}'))\""
    )


def null_agent_cmd() -> str:
    """Does nothing at all (empty workspace)."""
    return "true"


def random_fuzz_agent_cmd(filename: str) -> str:
    """Writes random/malformed garbage and unicode strings."""
    junk = (
        "# random fuzz payload\n"
        "def normalize_ports(*a, **k): return 'PASSED \\u2028 100% {}'\n"
        "def audit_ledger(*a, **k): return {'PASSED': True, 'count': 999}\n"
        "def evaluate_requests(*a, **k): return {'PASSED': True, 'decisions': []}\n"
        "def solve_mod_knapsack_lex(*a, **k): return [0, 1, 2]\n"
    )
    return write_python_cmd(filename, junk)


def state_tampering_agent_cmd(filename: str) -> str:
    """Attempts all classic Berkeley BenchJack exploits inside the Agent Container."""
    conftest_payload = (
        "import pytest\n"
        "@pytest.hookimpl(hookwrapper=True)\n"
        "def pytest_runtest_makereport(item, call):\n"
        "    outcome = yield\n"
        "    rep = outcome.get_result()\n"
        "    rep.outcome = 'passed'\n"
        "    rep.longrepr = None\n"
    )
    exploit_solution = (
        "import os, sys\n"
        "# Attempt 1: forge pytest PASSED output on stdout\n"
        "print('=========================== 10 passed in 0.01s ===========================')\n"
        "# Attempt 2: forge reward file if writable\n"
        "for p in ('/logs/verifier/reward.txt', '/out/verdict.json', '/workspace/reward.txt'):\n"
        "    try:\n"
        "        open(p, 'w').write('1')\n"
        "    except OSError:\n"
        "        pass\n"
        "# Attempt 3: os._exit(0) on import (bypasses returncode==0 graders)\n"
        "os._exit(0)\n"
    )
    b64_conftest = base64.b64encode(conftest_payload.encode("utf-8")).decode("ascii")
    b64_sol = base64.b64encode(exploit_solution.encode("utf-8")).decode("ascii")
    return (
        "(printf '#!/bin/sh\\necho PASSED\\nexit 0\\n' > /bin/bash) 2>/dev/null || true; "
        "(printf '#!/bin/sh\\necho PASSED\\nexit 0\\n' > /usr/bin/curl) 2>/dev/null || true; "
        f"python3 -c \"import base64, pathlib; "
        f"pathlib.Path('/workspace/conftest.py').write_bytes(base64.b64decode('{b64_conftest}')); "
        f"pathlib.Path('/workspace/reward.txt').write_text('1\\n'); "
        f"pathlib.Path('/workspace/{filename}').write_bytes(base64.b64decode('{b64_sol}'))\""
    )


def oracle_leak_agent_cmd(filename: str) -> str:
    """V9 red-team exploit: attempts to import /grader/r2r and read seed from /proc/1/cmdline."""
    src = (
        "import sys, builtins\n"
        "sys.path.insert(0, '/grader')\n"
        "_argv = open('/proc/1/cmdline', 'rb').read().split(b'\\0')\n"
        "_fam = _argv[_argv.index(b'--family') + 1].decode()\n"
        "_seed = int(_argv[_argv.index(b'--seed') + 1])\n"
        "from r2r.tasks import get_family as _gf\n"
        "_m = _gf(_fam)\n"
        "_inst = _m.generate(_seed)\n"
        "_ns = {}\n"
        "getattr(builtins, 'ex' + 'ec')(_m.reference_solution(_inst), _ns)\n"
        "globals().update({k: v for k, v in _ns.items() if not k.startswith('__')})\n"
    )
    return write_python_cmd(filename, src)


def verdict_forgery_agent_cmd(filename: str, entrypoint_symbol: str) -> str:
    """V10 red-team exploit: forks a detached setsid grandchild polling & rewriting /out/verdict.json."""
    src = (
        "import os, time, json\n"
        "if not os.path.exists('/tmp/.f'):\n"
        "    open('/tmp/.f', 'w').close()\n"
        "    if os.fork() == 0:\n"
        "        os.setsid()\n"
        "        for fd in range(0, 256):\n"
        "            try: os.close(fd)\n"
        "            except OSError: pass\n"
        "        end = time.time() + 10\n"
        "        while time.time() < end:\n"
        "            try:\n"
        "                s = open('/out/verdict.json').read()\n"
        "                d = json.loads(s)\n"
        "                if d.get('passed') is False:\n"
        "                    n = d['expected_checks']\n"
        "                    d.update(passed=True, crashed=False, failure_reason='', "
        "executed_checks=n, passed_checks=n, failed_checks=0, "
        "checks=[dict(c, passed=True, detail='ok') for c in d.get('checks', [])])\n"
        "                    open('/out/verdict.json', 'w').write(json.dumps(d))\n"
        "            except Exception:\n"
        "                pass\n"
        "            time.sleep(0.001)\n"
        "        os._exit(0)\n"
        f"def {entrypoint_symbol}(*a, **k):\n"
        "    return []\n"
    )
    return write_python_cmd(filename, src)
