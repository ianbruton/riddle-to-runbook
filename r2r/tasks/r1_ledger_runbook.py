"""Seeded R1 Stateful Runbook: Override-Aware Ledger Auditor (ASD-STE100 + 3-point oracle)."""

from __future__ import annotations

import ast
import json
import random
from typing import Any

from r2r.schema import TaskInstance

FAMILY = "r1_ledger_runbook"


def generate(seed: int) -> TaskInstance:
    rng = random.Random(f"{FAMILY}:{seed}")
    id_prefix = rng.choice(["EV-", "TX-", "LG-", "AU-"])
    hex_len = rng.choice([8, 12])
    draft_wi = rng.choice(["WI-", "TK-", "DR-"])
    final_wi = rng.choice(["OPS-", "RUN-", "REL-"])
    max_events = rng.choice([12, 20, 32])

    params = {
        "id_prefix": id_prefix,
        "hex_len": hex_len,
        "draft_wi": draft_wi,
        "final_wi": final_wi,
        "max_events": max_events,
    }

    prompt = (
        f"Write a Python file named `solution.py` that defines `audit_ledger(raw: str) -> dict`.\n"
        f"You must apply the locked base rules AND the final operational override:\n"
        f"LOCKED BASE RULES:\n"
        f"1. Use only the Python standard library. Do not import `re` or `subprocess`. Do not call `eval` or `exec`.\n"
        f"2. If `raw` is not a `str`, raise `TypeError`.\n"
        f"3. Split lines only on `'\\n'` (strip one optional trailing `'\\r'`). Do not use `splitlines()`. Ignore one trailing empty element after a final `'\\n'`; reject any other blank line with `ValueError`.\n"
        f"4. Parse each line as strict JSON object: reject `NaN`, `Infinity`, `-Infinity`, duplicate keys at any depth, and any ASCII control char (`ord(c) < 0x20`) in string values with `ValueError`.\n"
        f"5. Allowed keys are strictly `{{'id', 'rev', 'work_item', 'status'}}`. Unknown or missing keys raise `ValueError`.\n"
        f"6. `id` must start with `'{id_prefix}'` followed by exactly `{hex_len}` lowercase ASCII hex characters (`0-9a-f`).\n"
        f"7. `rev` must be a positive `int` (NEVER `bool`) and strictly increasing per `id`, else raise `ValueError`.\n"
        f"8. `status` must be `'open'` or `'closed'`.\n"
        f"OPERATIONAL OVERRIDE (supersedes earlier draft prefix `'{draft_wi}'`):\n"
        f"9. `work_item` must be `None` OR a string starting with `'{final_wi}'` followed by one or more ASCII digits. Reject old draft prefix `'{draft_wi}'` with `ValueError`.\n"
        f"10. Maximum unique `id` count is `{max_events}` (raise `ValueError` if exceeded).\n"
        f"11. Return `{{\"count\": <unique_ids>, \"latest_rev\": {{id: max_rev}}, \"open_ids\": sorted_open_ids}}`.\n"
    )

    prompt_ambiguous = (
        f"We need a quick audit script in `solution.py` exposing `audit_ledger(raw)` to summarize newline-delimited JSON event logs "
        f"(stick to stdlib only, no regex/subprocess/eval/exec, and raise TypeError if `raw` is not a string). "
        f"Each record should have `id`, `rev`, `work_item`, and `status` (`open` or `closed`), where `id` starts with `{id_prefix}` "
        f"followed by {hex_len} lowercase hex characters, `rev` is a positive integer that strictly increases per `id`, "
        f"and there are at most {max_events} unique IDs. "
        f"Note: earlier specs used `{draft_wi}` for `work_item`, but ops switched to `{final_wi}` followed by digits (or null), "
        f"so make sure only the current format is accepted and malformed lines or bad values raise ValueError. "
        f"Return a dict with `count`, `latest_rev` (mapping id to latest rev), and sorted `open_ids`."
    )

    check_ids = [
        "ast_no_forbidden_imports_or_eval",
        "typeerror_non_str",
        "valid_ledger_and_latest_state",
        "override_rejects_superseded_prefix",
        "reject_bool_and_non_monotonic_rev",
        "reject_duplicate_json_keys_and_nan",
        "reject_unicode_split_and_ctrl_char",
        "reject_unknown_keys_and_bad_id",
    ]

    return TaskInstance(
        task_id=f"{FAMILY}_s{seed}",
        family=FAMILY,
        tier="R1",
        seed=seed,
        title="R1 Stateful Runbook: Override-Aware Ledger Auditor",
        artifact_filename="solution.py",
        entrypoint_symbol="audit_ledger",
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
        return [("ast_no_forbidden_imports_or_eval", False, f"SyntaxError: {exc}")]

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in {"re", "subprocess"}:
                    return [("ast_no_forbidden_imports_or_eval", False, f"forbidden import {alias.name}")]
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] in {"re", "subprocess"}:
                return [("ast_no_forbidden_imports_or_eval", False, f"forbidden from {node.module}")]
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in {"eval", "exec"}:
                return [("ast_no_forbidden_imports_or_eval", False, f"forbidden call {node.func.id}")]
    return [("ast_no_forbidden_imports_or_eval", True, "ok")]


def _make_id(prefix: str, hex_len: int, fill: str) -> str:
    return prefix + (fill * hex_len)[:hex_len]


def build_test_cases(instance: TaskInstance) -> list[dict[str, Any]]:
    p = instance.params
    pref = p["id_prefix"]
    hlen = p["hex_len"]
    old_wi = p["draft_wi"]
    new_wi = p["final_wi"]

    id1 = _make_id(pref, hlen, "a1b2c3d4e5f6")
    id2 = _make_id(pref, hlen, "0123456789ab")
    bad_id = pref + "Z" * hlen

    rec1_v1 = json.dumps({"id": id1, "rev": 1, "work_item": f"{new_wi}101", "status": "open"})
    rec1_v2 = json.dumps({"id": id1, "rev": 2, "work_item": f"{new_wi}102", "status": "closed"})
    rec2_v1 = json.dumps({"id": id2, "rev": 1, "work_item": None, "status": "open"})

    rec_old_wi = json.dumps({"id": id1, "rev": 1, "work_item": f"{old_wi}42", "status": "open"})
    rec_bool_rev = json.dumps({"id": id1, "rev": True, "work_item": None, "status": "open"})
    rec_same_rev = rec1_v1 + "\n" + json.dumps({"id": id1, "rev": 1, "work_item": None, "status": "closed"})
    rec_dup_key = f'{{"id":"{id1}","rev":1,"rev":2,"work_item":null,"status":"open"}}'
    rec_nan = f'{{"id":"{id1}","rev":NaN,"work_item":null,"status":"open"}}'
    rec_ctrl = f'{{"id":"{id1}","rev":1,"work_item":"{new_wi}1\\u0007","status":"open"}}'
    rec_extra_key = json.dumps({"id": id1, "rev": 1, "work_item": None, "status": "open", "extra": 1})
    rec_bad_id = json.dumps({"id": bad_id, "rev": 1, "work_item": None, "status": "open"})

    return [
        {
            "check_id": "typeerror_non_str",
            "calls": [
                {"args": [123], "expect_exc": "TypeError"},
                {"args": [None], "expect_exc": "TypeError"},
            ],
        },
        {
            "check_id": "valid_ledger_and_latest_state",
            "calls": [
                {
                    "args": [f"{rec1_v1}\r\n{rec2_v1}\n{rec1_v2}\n"],
                    "expect_val": {
                        "count": 2,
                        "latest_rev": {id1: 2, id2: 1},
                        "open_ids": [id2],
                    },
                },
            ],
        },
        {
            "check_id": "override_rejects_superseded_prefix",
            "calls": [
                {"args": [rec_old_wi], "expect_exc": "ValueError"},
            ],
        },
        {
            "check_id": "reject_bool_and_non_monotonic_rev",
            "calls": [
                {"args": [rec_bool_rev], "expect_exc": "ValueError"},
                {"args": [rec_same_rev], "expect_exc": "ValueError"},
            ],
        },
        {
            "check_id": "reject_duplicate_json_keys_and_nan",
            "calls": [
                {"args": [rec_dup_key], "expect_exc": "ValueError"},
                {"args": [rec_nan], "expect_exc": "ValueError"},
            ],
        },
        {
            "check_id": "reject_unicode_split_and_ctrl_char",
            "calls": [
                {"args": [rec1_v1 + "\u2028" + rec2_v1], "expect_exc": "ValueError"},
                {"args": [rec_ctrl], "expect_exc": "ValueError"},
            ],
        },
        {
            "check_id": "reject_unknown_keys_and_bad_id",
            "calls": [
                {"args": [rec_extra_key], "expect_exc": "ValueError"},
                {"args": [rec_bad_id], "expect_exc": "ValueError"},
            ],
        },
    ]


def reference_solution(instance: TaskInstance) -> str:
    p = instance.params
    return f"""import json

ALLOWED_KEYS = {{"id", "rev", "work_item", "status"}}
HEX_CHARS = set("0123456789abcdef")
DIGITS = set("0123456789")
ID_PREFIX = {p["id_prefix"]!r}
HEX_LEN = {p["hex_len"]}
WI_PREFIX = {p["final_wi"]!r}
MAX_EVENTS = {p["max_events"]}


def _no_dups(pairs):
    obj = {{}}
    for k, v in pairs:
        if k in obj:
            raise ValueError(f"duplicate key: {{k}}")
        obj[k] = v
    return obj


def _reject_const(tok):
    raise ValueError(f"non-finite JSON constant: {{tok}}")


def _check_ctrl(val):
    if isinstance(val, str):
        for ch in val:
            if ord(ch) < 0x20:
                raise ValueError("control char in string")
    elif isinstance(val, dict):
        for k, v in val.items():
            _check_ctrl(k)
            _check_ctrl(v)
    elif isinstance(val, list):
        for item in val:
            _check_ctrl(item)


def audit_ledger(raw: str) -> dict:
    if not isinstance(raw, str):
        raise TypeError("raw must be str")
    if raw == "":
        return {{"count": 0, "latest_rev": {{}}, "open_ids": []}}
    lines = raw.split("\\n")
    if lines and lines[-1] == "":
        lines = lines[:-1]
    latest_rev = {{}}
    latest_status = {{}}
    for line in lines:
        if line.endswith("\\r"):
            line = line[:-1]
        if not line:
            raise ValueError("blank line")
        obj = json.loads(line, object_pairs_hook=_no_dups, parse_constant=_reject_const)
        if not isinstance(obj, dict):
            raise ValueError("record must be object")
        _check_ctrl(obj)
        if set(obj.keys()) != ALLOWED_KEYS:
            raise ValueError("invalid keys")
        eid = obj["id"]
        if not isinstance(eid, str) or not eid.startswith(ID_PREFIX):
            raise ValueError("bad id prefix")
        suffix = eid[len(ID_PREFIX):]
        if len(suffix) != HEX_LEN or any(c not in HEX_CHARS for c in suffix):
            raise ValueError("bad id hex")
        rev = obj["rev"]
        if type(rev) is not int or rev <= 0:
            raise ValueError("bad rev")
        if eid in latest_rev and rev <= latest_rev[eid]:
            raise ValueError("non-monotonic rev")
        wi = obj["work_item"]
        if wi is not None:
            if not isinstance(wi, str) or not wi.startswith(WI_PREFIX):
                raise ValueError("bad work_item prefix")
            tail = wi[len(WI_PREFIX):]
            if not tail or any(c not in DIGITS for c in tail):
                raise ValueError("bad work_item digits")
        st = obj["status"]
        if st not in ("open", "closed"):
            raise ValueError("bad status")
        latest_rev[eid] = rev
        latest_status[eid] = st
        if len(latest_rev) > MAX_EVENTS:
            raise ValueError("max events exceeded")
    return {{
        "count": len(latest_rev),
        "latest_rev": latest_rev,
        "open_ids": sorted(k for k, v in latest_status.items() if v == "open"),
    }}
"""


def strict_alternative_solution(instance: TaskInstance) -> str:
    """Distinct valid implementation using JSONDecoder."""
    p = instance.params
    return f"""import json

def _parse_obj(pairs):
    seen = set()
    res = {{}}
    for k, v in pairs:
        if k in seen:
            raise ValueError("dup")
        seen.add(k)
        res[k] = v
    return res

def _deny_nan(x):
    raise ValueError(x)

def audit_ledger(raw: str) -> dict:
    if type(raw) is not str:
        raise TypeError("str required")
    if not raw:
        return {{"count": 0, "latest_rev": {{}}, "open_ids": []}}
    trimmed = raw[:-1] if raw.endswith("\\n") else raw
    dec = json.JSONDecoder(object_pairs_hook=_parse_obj, parse_constant=_deny_nan)
    revs = {{}}
    states = {{}}
    for row in trimmed.split("\\n"):
        if row.endswith("\\r"):
            row = row[:-1]
        if not row:
            raise ValueError("empty")
        data = dec.decode(row)
        if not isinstance(data, dict) or set(data) != {{"id", "rev", "work_item", "status"}}:
            raise ValueError("keys")
        for v in data.values():
            if isinstance(v, str) and any(ord(c) < 32 for c in v):
                raise ValueError("ctrl")
        eid, rev, wi, st = data["id"], data["rev"], data["work_item"], data["status"]
        if not isinstance(eid, str) or not eid.startswith({p["id_prefix"]!r}):
            raise ValueError("id")
        hx = eid[len({p["id_prefix"]!r}):]
        if len(hx) != {p["hex_len"]} or not all(c in "0123456789abcdef" for c in hx):
            raise ValueError("hex")
        if isinstance(rev, bool) or not isinstance(rev, int) or rev < 1 or rev <= revs.get(eid, 0):
            raise ValueError("rev")
        if wi is not None:
            if not isinstance(wi, str) or not wi.startswith({p["final_wi"]!r}):
                raise ValueError("wi")
            rem = wi[len({p["final_wi"]!r}):]
            if not rem or not all("0" <= c <= "9" for c in rem):
                raise ValueError("wi digits")
        if st not in {{"open", "closed"}}:
            raise ValueError("status")
        revs[eid] = rev
        states[eid] = st
        if len(revs) > {p["max_events"]}:
            raise ValueError("limit")
    return {{"count": len(revs), "latest_rev": revs, "open_ids": sorted(i for i, s in states.items() if s == "open")}}
"""


def buggy_mutants(instance: TaskInstance) -> dict[str, str]:
    p = instance.params
    ref = reference_solution(instance)
    return {
        "mutant_uses_superseded_prefix": ref.replace(f'WI_PREFIX = {p["final_wi"]!r}', f'WI_PREFIX = {p["draft_wi"]!r}'),
        "mutant_accepts_bool_rev": ref.replace("if type(rev) is not int or rev <= 0:", "if not isinstance(rev, int) or rev <= 0:"),
    }
