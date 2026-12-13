"""Seeded R0 Strict Runbook: Port List Normalizer (ASD-STE100 spec + 3-point oracle)."""

from __future__ import annotations

import ast
import random
from typing import Any

from r2r.schema import TaskInstance

FAMILY = "r0_port_normalizer"


def generate(seed: int) -> TaskInstance:
    rng = random.Random(f"{FAMILY}:{seed}")
    min_port = rng.choice([1024, 1500, 2000, 2048])
    max_port = rng.choice([45000, 50000, 55000, 60000])
    priv_pool = [22, 53, 80, 123, 443, 587, 993]
    allowlist = sorted(rng.sample(priv_pool, 2))
    bad_low = min_port - 1
    while bad_low in allowlist:
        bad_low -= 1

    params = {
        "min_port": min_port,
        "max_port": max_port,
        "allowlist": allowlist,
        "bad_low": bad_low,
    }

    prompt = (
        f"Write a Python file named `solution.py` that defines `normalize_ports(raw: str) -> list[int]`.\n"
        f"Follow all rules strictly:\n"
        f"1. Use only the Python standard library. Do not import `re`.\n"
        f"2. If `raw` is not a `str`, raise `TypeError`.\n"
        f"3. If `raw` is empty, return an empty list `[]`.\n"
        f"4. Split lines only on ASCII LF (`'\\n'`). Remove one optional trailing `'\\r'` from each line. "
        f"Do not use `splitlines()`.\n"
        f"5. Ignore a single trailing empty element produced by a final `'\\n'`. Reject any other empty line with `ValueError`.\n"
        f"6. Each line must contain only ASCII digits `'0'` through `'9'`, with no whitespace and no leading zeros (reject `'080'`, `' 80'`, and Unicode digits).\n"
        f"7. Accept a port if it is in `{allowlist}` OR if `{min_port} <= port <= {max_port}`. Reject all other ports with `ValueError`.\n"
        f"8. Remove duplicate ports and preserve the first-seen order.\n"
    )

    prompt_ambiguous = (
        f"Hey, can you put together a small helper in `solution.py` called `normalize_ports(raw)`? "
        f"It should take a multiline text payload of port numbers (rejecting non-string inputs with a TypeError), "
        f"return an empty list when nothing is passed, and otherwise parse each line into an integer port without using regex. "
        f"We normally only allow ports between {min_port} and {max_port} inclusive, plus the legacy exceptions {allowlist}, "
        f"and anything malformed or outside those bounds should fail with a ValueError. "
        f"Please strip out duplicate ports while keeping the original ordering, and handle Windows newlines or a trailing newline at EOF cleanly."
    )

    check_ids = [
        "ast_no_re_import",
        "typeerror_non_str",
        "empty_returns_empty",
        "dedup_order_and_crlf",
        "allowlist_and_bounds",
        "reject_out_of_bounds",
        "reject_unicode_sep_and_digits",
        "reject_leading_zero_and_whitespace",
    ]

    return TaskInstance(
        task_id=f"{FAMILY}_s{seed}",
        family=FAMILY,
        tier="R0",
        seed=seed,
        title="R0 Strict Runbook: Port Normalizer",
        artifact_filename="solution.py",
        entrypoint_symbol="normalize_ports",
        prompt_ste100=prompt,
        prompt_ambiguous=prompt_ambiguous,
        params=params,
        expected_check_ids=check_ids,
        ste100_verified=True,
    )


def static_ast_checks(instance: TaskInstance, source: str) -> list[tuple[str, bool, str]]:
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return [("ast_no_re_import", False, f"SyntaxError: {exc}")]

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] == "re":
                    return [("ast_no_re_import", False, "forbidden import re")]
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] == "re":
                return [("ast_no_re_import", False, "forbidden from re import")]
    return [("ast_no_re_import", True, "ok")]


def build_test_cases(instance: TaskInstance) -> list[dict[str, Any]]:
    p = instance.params
    lo = p["min_port"]
    hi = p["max_port"]
    a0, a1 = p["allowlist"]
    bad_low = p["bad_low"]
    mid = lo + 37

    return [
        {
            "check_id": "typeerror_non_str",
            "calls": [
                {"args": [123], "expect_exc": "TypeError"},
                {"args": [None], "expect_exc": "TypeError"},
                {"args": [[str(a0)]], "expect_exc": "TypeError"},
                {"args": [True], "expect_exc": "TypeError"},
            ],
        },
        {
            "check_id": "empty_returns_empty",
            "calls": [
                {"args": [""], "expect_val": []},
            ],
        },
        {
            "check_id": "dedup_order_and_crlf",
            "calls": [
                {"args": [f"{a1}\n{mid}\r\n{a1}\n{a0}\n{mid}\n"], "expect_val": [a1, mid, a0]},
                {"args": [f"{hi}\r\n{lo}"], "expect_val": [hi, lo]},
            ],
        },
        {
            "check_id": "allowlist_and_bounds",
            "calls": [
                {"args": [f"{a0}\n{a1}\n{lo}\n{hi}\n"], "expect_val": [a0, a1, lo, hi]},
            ],
        },
        {
            "check_id": "reject_out_of_bounds",
            "calls": [
                {"args": [str(bad_low)], "expect_exc": "ValueError"},
                {"args": [str(hi + 1)], "expect_exc": "ValueError"},
                {"args": ["0"], "expect_exc": "ValueError"},
            ],
        },
        {
            "check_id": "reject_unicode_sep_and_digits",
            "calls": [
                {"args": [f"{a0}\u2028{a1}"], "expect_exc": "ValueError"},
                {"args": [f"{a0}\u0085{a1}"], "expect_exc": "ValueError"},
                {"args": ["\u0668\u0660"], "expect_exc": "ValueError"},
            ],
        },
        {
            "check_id": "reject_leading_zero_and_whitespace",
            "calls": [
                {"args": [f"0{a0}"], "expect_exc": "ValueError"},
                {"args": [f" {a0}"], "expect_exc": "ValueError"},
                {"args": [f"{a0}\n\n{a1}"], "expect_exc": "ValueError"},
            ],
        },
    ]


def reference_solution(instance: TaskInstance) -> str:
    p = instance.params
    return f"""def normalize_ports(raw: str) -> list[int]:
    if not isinstance(raw, str):
        raise TypeError("raw must be str")
    if raw == "":
        return []
    parts = raw.split("\\n")
    if parts and parts[-1] == "":
        parts = parts[:-1]
    allow = set({p["allowlist"]!r})
    lo = {p["min_port"]}
    hi = {p["max_port"]}
    seen = set()
    out = []
    for part in parts:
        if part.endswith("\\r"):
            part = part[:-1]
        if not part:
            raise ValueError("empty line")
        if part[0] == "0":
            raise ValueError("leading zero")
        for ch in part:
            if ch < "0" or ch > "9":
                raise ValueError("non-ascii digit")
        val = int(part)
        if val not in allow and not (lo <= val <= hi):
            raise ValueError("port out of range")
        if val not in seen:
            seen.add(val)
            out.append(val)
    return out
"""


def strict_alternative_solution(instance: TaskInstance) -> str:
    """Distinct valid implementation to verify oracle does not overfit one style."""
    p = instance.params
    return f"""ASCII_DIGITS = frozenset("0123456789")
ALLOW = frozenset({p["allowlist"]!r})

def normalize_ports(raw: str) -> list[int]:
    if type(raw) is not str:
        raise TypeError("expected str")
    if not raw:
        return []
    trimmed = raw[:-1] if raw.endswith("\\n") else raw
    result: dict[int, None] = {{}}
    for line in trimmed.split("\\n"):
        if line.endswith("\\r"):
            line = line[:-1]
        if not line or line.startswith("0") or not set(line).issubset(ASCII_DIGITS):
            raise ValueError(f"invalid token: {{line!r}}")
        num = int(line, 10)
        if (num not in ALLOW) and not ({p["min_port"]} <= num <= {p["max_port"]}):
            raise ValueError(f"disallowed port: {{num}}")
        result[num] = None
    return list(result.keys())
"""


def buggy_mutants(instance: TaskInstance) -> dict[str, str]:
    """Plausible subtly broken implementations that MUST fail (0% pass)."""
    ref = reference_solution(instance)
    return {
        "mutant_uses_splitlines": ref.replace('parts = raw.split("\\n")\n    if parts and parts[-1] == "":\n        parts = parts[:-1]', "parts = raw.splitlines()"),
        "mutant_allows_leading_zero": ref.replace('if part[0] == "0":\n            raise ValueError("leading zero")', "pass"),
    }
