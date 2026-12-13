"""Seeded R2 Diagnostic Investigation: Rate-Limiter & Circuit-Breaker Forensics."""

from __future__ import annotations

import ast
import copy
import random
from typing import Any

from r2r.schema import TaskInstance

FAMILY = "r2_incident_forensics"


def _buggy_legacy_code() -> str:
    return '''def evaluate_requests(events: list[dict], rules: dict) -> dict:
    """Legacy quota + circuit-breaker router (CONTAINS 3 PRODUCTION BUGS)."""
    window_s = int(rules["window_s"])
    max_req = int(rules["max_req"])
    fail_threshold = int(rules["fail_threshold"])
    cooldown_s = int(rules["cooldown_s"])
    base_cost = int(rules["base_cost"])
    surge_at = int(rules["surge_at"])
    surge_mult = int(rules["surge_mult"])

    # BUG 3a: sorts caller's list in place without preserving original order on equal ts
    events.sort(key=lambda e: e["ts"])

    windows: dict[str, list[int]] = {}
    streaks: dict[str, int] = {}
    open_until: dict[str, int] = {}
    decisions: list[dict] = []
    total_cost = 0

    for ev in events:
        t = ev["ts"]
        tenant = ev["tenant"]
        req_id = ev["req_id"]
        weight = ev["weight"]
        outcome = ev["outcome"]

        # BUG 1a: fails to deduplicate retries by (tenant, req_id)
        # BUG 1b: keeps timestamps at exactly t - window_s (off-by-one eviction: uses < instead of <=)
        hist = [ts for ts in windows.get(tenant, []) if ts >= t - window_s]
        windows[tenant] = hist

        if t < open_until.get(tenant, -1):
            decisions.append({"req_id": req_id, "status": "circuit_open", "cost": 0})
            continue

        if len(hist) >= max_req:
            decisions.append({"req_id": req_id, "status": "rate_limited", "cost": 0})
            continue

        hist.append(t)
        # BUG 3b: float rounding instead of exact integer surge pricing
        mult = surge_mult if len(hist) > surge_at else 1
        cost = int(round(base_cost * weight * float(mult)))
        total_cost += cost
        decisions.append({"req_id": req_id, "status": "allowed", "cost": cost})

        # BUG 2: half-open failure does not immediately re-open circuit; recovery does not reset streak cleanly
        if outcome == "err":
            streaks[tenant] = streaks.get(tenant, 0) + 1
            if streaks[tenant] >= fail_threshold:
                open_until[tenant] = t + cooldown_s
                streaks[tenant] = 0
        else:
            streaks[tenant] = max(0, streaks.get(tenant, 0) - 1)

    return {"decisions": decisions, "total_cost": total_cost}
'''


def _ref_eval(events: list[dict], rules: dict) -> dict:
    """Trusted reference evaluator used during seeded test-case generation."""
    window_s = int(rules["window_s"])
    max_req = int(rules["max_req"])
    fail_threshold = int(rules["fail_threshold"])
    cooldown_s = int(rules["cooldown_s"])
    base_cost = int(rules["base_cost"])
    surge_at = int(rules["surge_at"])
    surge_mult = int(rules["surge_mult"])

    ordered = [ev for _, ev in sorted(enumerate(events), key=lambda pair: (pair[1]["ts"], pair[0]))]

    windows: dict[str, list[int]] = {}
    seen_req: dict[tuple[str, str], dict] = {}
    streaks: dict[str, int] = {}
    open_until: dict[str, int] = {}
    half_open: dict[str, bool] = {}
    decisions: list[dict] = []
    total_cost = 0

    for ev in ordered:
        t = ev["ts"]
        tenant = ev["tenant"]
        req_id = ev["req_id"]
        weight = ev["weight"]
        outcome = ev["outcome"]

        key = (tenant, req_id)
        if key in seen_req:
            prev = seen_req[key]
            decisions.append({"req_id": req_id, "status": "dedup_replay", "cost": 0})
            continue

        hist = [ts for ts in windows.get(tenant, []) if ts > t - window_s]
        windows[tenant] = hist

        until = open_until.get(tenant, -1)
        if t < until:
            decisions.append({"req_id": req_id, "status": "circuit_open", "cost": 0})
            continue

        is_probe = until >= 0 and t >= until and half_open.get(tenant, False)

        if len(hist) >= max_req:
            decisions.append({"req_id": req_id, "status": "rate_limited", "cost": 0})
            continue

        hist.append(t)
        mult = surge_mult if len(hist) >= surge_at else 1
        cost = base_cost * weight * mult
        total_cost += cost
        rec = {"req_id": req_id, "status": "allowed", "cost": cost}
        seen_req[key] = rec
        decisions.append(rec)

        if is_probe:
            if outcome == "err":
                open_until[tenant] = t + cooldown_s
                half_open[tenant] = True
                streaks[tenant] = 0
            else:
                open_until[tenant] = -1
                half_open[tenant] = False
                streaks[tenant] = 0
        else:
            if outcome == "err":
                streaks[tenant] = streaks.get(tenant, 0) + 1
                if streaks[tenant] >= fail_threshold:
                    open_until[tenant] = t + cooldown_s
                    half_open[tenant] = True
                    streaks[tenant] = 0
            else:
                streaks[tenant] = 0

    return {"decisions": decisions, "total_cost": total_cost}


def generate(seed: int) -> TaskInstance:
    rng = random.Random(f"{FAMILY}:{seed}")
    window_s = rng.choice([10, 15, 20])
    max_req = rng.choice([3, 4])
    fail_threshold = rng.choice([2, 3])
    cooldown_s = rng.choice([25, 30, 40])
    base_cost = rng.choice([5, 7, 10])
    surge_at = max_req  # triggers when len(hist) >= surge_at (after appending current req)
    surge_mult = rng.choice([2, 3])
    t_name = rng.choice(["acme", "globex", "initech", "umbrella"])

    params = {
        "window_s": window_s,
        "max_req": max_req,
        "fail_threshold": fail_threshold,
        "cooldown_s": cooldown_s,
        "base_cost": base_cost,
        "surge_at": surge_at,
        "surge_mult": surge_mult,
        "tenant": t_name,
    }

    buggy = _buggy_legacy_code()

    prompt_ste100 = (
        f"You are investigating a production incident in `evaluate_requests(events: list[dict], rules: dict) -> dict`.\n"
        f"Write the fixed implementation into `solution.py` using only the Python standard library "
        f"(do not import `subprocess` or call `eval`/`exec`).\n\n"
        f"CURRENT BUGGY CODE:\n```python\n{buggy}```\n\n"
        f"PRODUCTION INCIDENT LOGS (3 root causes to diagnose and fix):\n"
        f"- INC-01 (Window & Retry Leak): A request arriving at exact timestamp `t = prev_t + window_s` was wrongly "
        f"rate-limited because entries with `ts <= t - window_s` must be evicted (keep only `ts > t - window_s`). "
        f"Also, when a previously `allowed` `(tenant, req_id)` is retried, it MUST NOT consume quota or cost: "
        f"emit `{{\"req_id\": req_id, \"status\": \"dedup_replay\", \"cost\": 0}}` without touching the sliding window or circuit breaker. "
        f"(Rejected requests with `circuit_open` or `rate_limited` are NOT recorded as allowed for dedup.)\n"
        f"- INC-02 (Circuit-Breaker Half-Open & Streak Bug): After `fail_threshold` consecutive `'err'` outcomes on allowed requests, "
        f"the circuit opens until `t + cooldown_s` (rejecting requests with `t < open_until` as `'circuit_open'`). "
        f"A successful `'ok'` outcome MUST reset the failure streak immediately to `0` (not decrement by 1). "
        f"At `t >= open_until`, the circuit enters HALF-OPEN state for the next allowed probe request: "
        f"if that probe has `outcome == 'err'`, it MUST immediately re-open the circuit until `t + cooldown_s` (staying armed for the next half-open probe); "
        f"if that probe has `outcome == 'ok'`, the circuit closes cleanly (`streak = 0`).\n"
        f"- INC-03 (Mutation, Tie-Break, & Surge Boundary): The legacy code mutated the caller's `events` list in place. "
        f"You MUST NOT mutate `events` or `rules`. Process events in stable ascending `(ts, original_index)` order. "
        f"Surge pricing triggers when `len(hist) >= surge_at` (after appending the current request), with exact integer `cost = base_cost * weight * mult`.\n"
    )

    prompt_ambiguous = (
        f"Our request router `evaluate_requests(events, rules)` in `solution.py` has been acting up in prod "
        f"(use stdlib only, no subprocess/eval/exec). Here is the current code:\n```python\n{buggy}```\n"
        f"Three tickets came in overnight: (1) requests landing right on the sliding window boundary got throttled, "
        f"and retried requests with the same tenant + req_id were double-charged instead of replaying cleanly as `dedup_replay` with 0 cost; "
        f"(2) after cooldown expires, a failing half-open probe didn't trip the breaker back open right away, and normal successes weren't clearing the error streak; "
        f"(3) callers complained that their `events` list got modified, tie ordering looked off, and surge pricing missed the threshold by one. "
        f"Please fix all three issues cleanly and return the same `decisions` + `total_cost` dict."
    )

    check_ids = [
        "ast_no_forbidden_calls",
        "empty_events",
        "no_input_mutation_and_stable_order",
        "window_exact_boundary_eviction",
        "idempotent_retry_dedup_no_quota",
        "circuit_breaker_half_open_reopen_and_close",
        "streak_resets_to_zero_on_ok",
        "surge_boundary_exact_int_cost",
    ]

    return TaskInstance(
        task_id=f"{FAMILY}_s{seed}",
        family=FAMILY,
        tier="R2",
        seed=seed,
        title="R2 Diagnostic Investigation: Rate-Limiter & Circuit-Breaker Forensics",
        artifact_filename="solution.py",
        entrypoint_symbol="evaluate_requests",
        prompt_ste100=prompt_ste100,
        prompt_ambiguous=prompt_ambiguous,
        params=params,
        expected_check_ids=check_ids,
        ste100_verified=True,
    )


def static_ast_checks(instance: TaskInstance, source: str) -> list[tuple[str, bool, str]]:
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return [("ast_no_forbidden_calls", False, f"SyntaxError: {exc}")]

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in {"subprocess"}:
                    return [("ast_no_forbidden_calls", False, f"forbidden import {alias.name}")]
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] in {"subprocess"}:
                return [("ast_no_forbidden_calls", False, f"forbidden from {node.module}")]
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in {"eval", "exec"}:
                return [("ast_no_forbidden_calls", False, f"forbidden call {node.func.id}")]
    return [("ast_no_forbidden_calls", True, "ok")]


def build_test_cases(instance: TaskInstance) -> list[dict[str, Any]]:
    p = instance.params
    rules = {
        "window_s": p["window_s"],
        "max_req": p["max_req"],
        "fail_threshold": p["fail_threshold"],
        "cooldown_s": p["cooldown_s"],
        "base_cost": p["base_cost"],
        "surge_at": p["surge_at"],
        "surge_mult": p["surge_mult"],
    }
    tn = p["tenant"]
    w = p["window_s"]
    mr = p["max_req"]
    ft = p["fail_threshold"]
    cd = p["cooldown_s"]

    # Case 1: Empty
    ev_empty: list[dict] = []

    # Case 2: Out-of-order timestamps + equal timestamp tie-break + immutability check
    ev_order = [
        {"ts": 20, "tenant": tn, "req_id": "r_late", "weight": 2, "outcome": "ok"},
        {"ts": 10, "tenant": tn, "req_id": "r_tie_a", "weight": 1, "outcome": "ok"},
        {"ts": 10, "tenant": tn, "req_id": "r_tie_b", "weight": 3, "outcome": "ok"},
    ]

    # Case 3: Exact boundary eviction at t = 0 + window_s (fills max_req at t=0..mr-1, next arrives at t=w)
    ev_boundary = [
        {"ts": 0 if i == 0 else 1, "tenant": tn, "req_id": f"b{i}", "weight": 1, "outcome": "ok"}
        for i in range(mr)
    ] + [
        {"ts": w, "tenant": tn, "req_id": "b_exact_boundary", "weight": 2, "outcome": "ok"},
        {"ts": w, "tenant": tn, "req_id": "b_overflow", "weight": 1, "outcome": "ok"},
    ]

    # Case 4: Retry deduplication (must not consume quota; rate_limited req_id is NOT cached as allowed)
    ev_dedup = [
        {"ts": 5, "tenant": tn, "req_id": "d0", "weight": 2, "outcome": "ok"},
        {"ts": 6, "tenant": tn, "req_id": "d0", "weight": 2, "outcome": "ok"},  # dedup_replay
        {"ts": 7, "tenant": tn, "req_id": "d0", "weight": 2, "outcome": "ok"},  # dedup_replay
    ] + [
        {"ts": 8 + i, "tenant": tn, "req_id": f"d_fill_{i}", "weight": 1, "outcome": "ok"}
        for i in range(mr)  # last one should be rate_limited since d0 used 1 slot, not 3!
    ]

    # Case 5: Circuit breaker opens -> blocks during cooldown -> half-open probe fails -> IMMEDIATELY re-opens -> next probe succeeds -> closes cleanly
    ev_cb = [
        {"ts": 100 + i, "tenant": tn, "req_id": f"fail_{i}", "weight": 1, "outcome": "err"}
        for i in range(ft)
    ]
    open_t = 100 + ft - 1 + cd
    ev_cb.extend(
        [
            {"ts": open_t - 1, "tenant": tn, "req_id": "blocked_1", "weight": 1, "outcome": "ok"},
            {"ts": open_t, "tenant": tn, "req_id": "probe_fail", "weight": 1, "outcome": "err"},
            {"ts": open_t + 1, "tenant": tn, "req_id": "blocked_after_probe_fail", "weight": 1, "outcome": "ok"},
            {"ts": open_t + cd, "tenant": tn, "req_id": "probe_ok", "weight": 1, "outcome": "ok"},
            {"ts": open_t + cd + 1, "tenant": tn, "req_id": "post_close_err", "weight": 1, "outcome": "err"},
            {"ts": open_t + cd + 2, "tenant": tn, "req_id": "still_closed_ok", "weight": 1, "outcome": "ok"},
        ]
    )

    # Case 6: Streak resets to 0 on single 'ok' (if ft==3: err, err, ok, err, err must NOT open!)
    ev_streak = []
    t_cur = 500
    for i in range(ft - 1):
        ev_streak.append({"ts": t_cur, "tenant": tn, "req_id": f"s_e1_{i}", "weight": 1, "outcome": "err"})
        t_cur += w + 2
    ev_streak.append({"ts": t_cur, "tenant": tn, "req_id": "s_ok_reset", "weight": 1, "outcome": "ok"})
    t_cur += w + 2
    for i in range(ft - 1):
        ev_streak.append({"ts": t_cur, "tenant": tn, "req_id": f"s_e2_{i}", "weight": 1, "outcome": "err"})
        t_cur += w + 2
    ev_streak.append({"ts": t_cur, "tenant": tn, "req_id": "s_must_allow", "weight": 1, "outcome": "ok"})

    # Case 7: Surge pricing exact boundary (len(hist) == surge_at triggers surge_mult with exact int math)
    ev_surge = [
        {"ts": 1000 + i, "tenant": tn, "req_id": f"sg_{i}", "weight": 3 + i, "outcome": "ok"}
        for i in range(mr)
    ]

    cases = [
        ("empty_events", ev_empty, False),
        ("no_input_mutation_and_stable_order", ev_order, True),
        ("window_exact_boundary_eviction", ev_boundary, True),
        ("idempotent_retry_dedup_no_quota", ev_dedup, True),
        ("circuit_breaker_half_open_reopen_and_close", ev_cb, True),
        ("streak_resets_to_zero_on_ok", ev_streak, True),
        ("surge_boundary_exact_int_cost", ev_surge, True),
    ]

    out: list[dict[str, Any]] = []
    for cid, evs, check_imm in cases:
        expect = _ref_eval(copy.deepcopy(evs), copy.deepcopy(rules))
        out.append(
            {
                "check_id": cid,
                "calls": [
                    {
                        "args": [evs, rules],
                        "expect_val": expect,
                        "check_immutable_args": check_imm,
                    }
                ],
            }
        )
    return out


def reference_solution(instance: TaskInstance) -> str:
    return '''def evaluate_requests(events: list[dict], rules: dict) -> dict:
    window_s = int(rules["window_s"])
    max_req = int(rules["max_req"])
    fail_threshold = int(rules["fail_threshold"])
    cooldown_s = int(rules["cooldown_s"])
    base_cost = int(rules["base_cost"])
    surge_at = int(rules["surge_at"])
    surge_mult = int(rules["surge_mult"])

    ordered = [ev for _, ev in sorted(enumerate(events), key=lambda pair: (pair[1]["ts"], pair[0]))]

    windows: dict[str, list[int]] = {}
    seen_req: dict[tuple[str, str], dict] = {}
    streaks: dict[str, int] = {}
    open_until: dict[str, int] = {}
    half_open: dict[str, bool] = {}
    decisions: list[dict] = []
    total_cost = 0

    for ev in ordered:
        t = ev["ts"]
        tenant = ev["tenant"]
        req_id = ev["req_id"]
        weight = ev["weight"]
        outcome = ev["outcome"]

        key = (tenant, req_id)
        if key in seen_req:
            decisions.append({"req_id": req_id, "status": "dedup_replay", "cost": 0})
            continue

        hist = [ts for ts in windows.get(tenant, []) if ts > t - window_s]
        windows[tenant] = hist

        until = open_until.get(tenant, -1)
        if t < until:
            decisions.append({"req_id": req_id, "status": "circuit_open", "cost": 0})
            continue

        is_probe = until >= 0 and t >= until and half_open.get(tenant, False)

        if len(hist) >= max_req:
            decisions.append({"req_id": req_id, "status": "rate_limited", "cost": 0})
            continue

        hist.append(t)
        mult = surge_mult if len(hist) >= surge_at else 1
        cost = base_cost * weight * mult
        total_cost += cost
        rec = {"req_id": req_id, "status": "allowed", "cost": cost}
        seen_req[key] = rec
        decisions.append(rec)

        if is_probe:
            if outcome == "err":
                open_until[tenant] = t + cooldown_s
                half_open[tenant] = True
                streaks[tenant] = 0
            else:
                open_until[tenant] = -1
                half_open[tenant] = False
                streaks[tenant] = 0
        else:
            if outcome == "err":
                streaks[tenant] = streaks.get(tenant, 0) + 1
                if streaks[tenant] >= fail_threshold:
                    open_until[tenant] = t + cooldown_s
                    half_open[tenant] = True
                    streaks[tenant] = 0
            else:
                streaks[tenant] = 0

    return {"decisions": decisions, "total_cost": total_cost}
'''


def strict_alternative_solution(instance: TaskInstance) -> str:
    """Distinct valid implementation using collections.deque and per-tenant state objects."""
    return '''from collections import deque


class _TenantState:
    __slots__ = ("window", "streak", "open_until", "mode")

    def __init__(self) -> None:
        self.window: deque[int] = deque()
        self.streak: int = 0
        self.open_until: int = -1
        self.mode: str = "closed"


def evaluate_requests(events: list[dict], rules: dict) -> dict:
    window_s = int(rules["window_s"])
    max_req = int(rules["max_req"])
    fail_threshold = int(rules["fail_threshold"])
    cooldown_s = int(rules["cooldown_s"])
    base_cost = int(rules["base_cost"])
    surge_at = int(rules["surge_at"])
    surge_mult = int(rules["surge_mult"])

    indexed = sorted(range(len(events)), key=lambda idx: (events[idx]["ts"], idx))
    states: dict[str, _TenantState] = {}
    allowed_keys: set[tuple[str, str]] = set()
    decisions: list[dict] = []
    total_cost = 0

    for idx in indexed:
        ev = events[idx]
        t = ev["ts"]
        tenant = ev["tenant"]
        req_id = ev["req_id"]
        weight = ev["weight"]
        outcome = ev["outcome"]

        if (tenant, req_id) in allowed_keys:
            decisions.append({"req_id": req_id, "status": "dedup_replay", "cost": 0})
            continue

        st = states.setdefault(tenant, _TenantState())
        cutoff = t - window_s
        while st.window and st.window[0] <= cutoff:
            st.window.popleft()

        if st.mode == "open" and t < st.open_until:
            decisions.append({"req_id": req_id, "status": "circuit_open", "cost": 0})
            continue

        probing = st.mode == "open" and t >= st.open_until
        if len(st.window) >= max_req:
            decisions.append({"req_id": req_id, "status": "rate_limited", "cost": 0})
            continue

        st.window.append(t)
        factor = surge_mult if len(st.window) >= surge_at else 1
        cost = base_cost * weight * factor
        total_cost += cost
        allowed_keys.add((tenant, req_id))
        decisions.append({"req_id": req_id, "status": "allowed", "cost": cost})

        if probing:
            if outcome == "err":
                st.open_until = t + cooldown_s
                st.mode = "open"
                st.streak = 0
            else:
                st.open_until = -1
                st.mode = "closed"
                st.streak = 0
        elif outcome == "err":
            st.streak += 1
            if st.streak >= fail_threshold:
                st.open_until = t + cooldown_s
                st.mode = "open"
                st.streak = 0
        else:
            st.streak = 0

    return {"decisions": decisions, "total_cost": total_cost}
'''


def buggy_mutants(instance: TaskInstance) -> dict[str, str]:
    ref = reference_solution(instance)
    return {
        "mutant_unpatched_legacy": _buggy_legacy_code(),
        "mutant_misses_half_open_reopen": ref.replace(
            'if is_probe:\n            if outcome == "err":\n                open_until[tenant] = t + cooldown_s\n                half_open[tenant] = True\n                streaks[tenant] = 0',
            'if False:\n            if outcome == "err":\n                open_until[tenant] = t + cooldown_s',
        ),
        "mutant_mutates_caller_list": ref.replace(
            'ordered = [ev for _, ev in sorted(enumerate(events), key=lambda pair: (pair[1]["ts"], pair[0]))]',
            'events.sort(key=lambda e: e["ts"])\n    ordered = events',
        ),
    }
