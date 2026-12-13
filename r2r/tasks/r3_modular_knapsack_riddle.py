"""Seeded R3 Indivisible Algorithmic Synthesis: Gapped Modular Knapsack with Exact Lexicographic Tie-Breaking."""

from __future__ import annotations

import ast
import random
from typing import Any

from r2r.schema import TaskInstance

FAMILY = "r3_modular_knapsack_riddle"


def _oracle_solve(
    items: list[list[int]],
    cap: int,
    mod_m: int,
    target_r: int,
    min_gap: int,
) -> list[int]:
    """Exact O(N * cap * mod_m) backward DP returning the lexicographically smallest optimal index list."""
    n = len(items)
    if n == 0 or cap <= 0 or mod_m <= 0 or min_gap < 1:
        return []
    target_r %= mod_m

    NEG = -10**18
    # dp[i][w][r] = maximum total value of a NON-EMPTY valid subset from items[i:]
    # with total weight <= w and sum(tag) % mod_m == r.
    # Base: dp[n] = all NEG.
    dp = [[[NEG] * mod_m for _ in range(cap + 1)] for _ in range(n + 1)]

    for i in range(n - 1, -1, -1):
        val, wt, tag = items[i]
        t_mod = tag % mod_m
        next_i = i + min_gap if (i + min_gap) <= n else n
        nxt_skip = dp[i + 1]
        nxt_take = dp[next_i]
        cur = dp[i]

        for w in range(cap + 1):
            row_cur = cur[w]
            row_skip = nxt_skip[w]
            for r in range(mod_m):
                best = row_skip[r]
                if wt <= w:
                    # Option A: stop after taking i alone
                    if t_mod == r and val > best:
                        best = val
                    # Option B: take i and continue from next_i
                    rem_r = (r - t_mod) % mod_m
                    sub = nxt_take[w - wt][rem_r]
                    if sub != NEG:
                        cand = val + sub
                        if cand > best:
                            best = cand
                row_cur[r] = best

    best_total = dp[0][cap][target_r]
    if best_total == NEG:
        return []

    # Reconstruct lexicographically smallest index list greedily from i=0.
    # Proof: at index i, choosing i produces [i, ...] which is strictly lex-smaller than any [j, ...] (j > i).
    # Furthermore, stopping after [i] is strictly lex-smaller than any extension [i, k, ...].
    ans: list[int] = []
    i = 0
    w = cap
    r = target_r
    rem_val = best_total

    while i < n:
        val, wt, tag = items[i]
        t_mod = tag % mod_m
        took = False
        if wt <= w:
            # First check stopping at i (lex-smallest among all choices that take i)
            if t_mod == r and val == rem_val:
                ans.append(i)
                return ans
            # Next check taking i and continuing at i + min_gap
            next_i = i + min_gap if (i + min_gap) <= n else n
            rem_r = (r - t_mod) % mod_m
            sub = dp[next_i][w - wt][rem_r]
            if sub != NEG and val + sub == rem_val:
                ans.append(i)
                w -= wt
                r = rem_r
                rem_val -= val
                i = next_i
                took = True
        if not took:
            i += 1
    return ans


def generate(seed: int) -> TaskInstance:
    rng = random.Random(f"{FAMILY}:{seed}")
    mod_m = rng.choice([7, 9, 11])
    target_r = rng.randint(1, mod_m - 1)
    min_gap = rng.choice([2, 3])
    cap_small = rng.choice([12, 14, 16])
    cap_large = rng.choice([55, 65, 75])

    params = {
        "mod_m": mod_m,
        "target_r": target_r,
        "min_gap": min_gap,
        "cap_small": cap_small,
        "cap_large": cap_large,
        "seed": seed,
    }

    prompt_ste100 = (
        f"Write a Python file named `solution.py` that defines:\n"
        f"  `solve_mod_knapsack_lex(items: list[list[int]], cap: int, mod_m: int, target_r: int, min_gap: int) -> list[int]`\n\n"
        f"SPECIFICATION (exact mathematical requirements):\n"
        f"1. Use only the Python standard library. Do not import `subprocess` or call `eval`/`exec`.\n"
        f"2. `items` is a 0-indexed list of `N` items, where `items[i] = [value, weight, tag]` (all integers; `weight >= 1`, `value >= 0`, `tag >= 0`).\n"
        f"3. Select a NON-EMPTY sorted list of indices `0 <= i_1 < i_2 < ... < i_k < N` (`k >= 1`) such that:\n"
        f"   a) Gap constraint: `i_(t+1) - i_t >= min_gap` for all consecutive chosen indices.\n"
        f"   b) Capacity constraint: `sum(items[i][1]) <= cap`.\n"
        f"   c) Modular target constraint: `(sum(items[i][2]) % mod_m) == (target_r % mod_m)`.\n"
        f"4. Objective: Maximize `sum(items[i][0])`.\n"
        f"5. Strict Tie-Breaking: Among ALL valid non-empty index lists that achieve the maximum total value, "
        f"return the LEXICOGRAPHICALLY SMALLEST Python list of indices (standard Python list comparison, e.g. `[0, 4] < [1, 3]` and `[0] < [0, 3]`).\n"
        f"6. If `items` is empty, `cap <= 0`, or NO non-empty subset satisfies all constraints, return `[]`.\n"
        f"7. Performance bound: Your algorithm must solve `N = 85`, `cap = 75`, `mod_m = 11` well under 1 second in pure Python "
        f"(exponential brute force will time out).\n"
    )

    check_ids = [
        "ast_no_forbidden_calls",
        "empty_and_infeasible",
        "greedy_trap_mod_and_gap",
        "lex_tiebreak_earliest_index",
        "lex_tiebreak_shorter_prefix_zero_val",
        "seeded_medium_instance",
        "large_n85_complexity_stress",
    ]

    return TaskInstance(
        task_id=f"{FAMILY}_s{seed}",
        family=FAMILY,
        tier="R3",
        seed=seed,
        title="R3 Algorithmic Riddle: Gapped Modular Knapsack (Exact Lex-Smallest DP)",
        artifact_filename="solution.py",
        entrypoint_symbol="solve_mod_knapsack_lex",
        prompt_ste100=prompt_ste100,
        prompt_ambiguous="",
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
    m = p["mod_m"]
    r = p["target_r"]
    g = p["min_gap"]
    rng = random.Random(f"{FAMILY}:cases:{p['seed']}")

    # 1. Empty & infeasible (all tags == 0 while target_r != 0)
    infeasible_items = [[50, 2, 0], [60, 2, 0], [70, 2, 0], [80, 2, 0]]

    # 2. Greedy trap: index 0 has highest value/weight ratio & blocks index 1,
    #    but skipping 0 to take 1 + (1+g) beats 0 and hits target_r!
    greedy_items = [
        [100, 3, r],          # 0: tempting greedy pick (val=100, hits r)
        [75, 3, 1],           # 1: blocked by 0 if min_gap>=2
        [10, 2, 0],           # 2: filler
        [75, 3, (r - 1) % m], # 3: works when g==2
        [80, 3, (r - 1) % m], # 4: works when g==3 (1+3=4 -> total 155 > 100)
    ]

    # 3. Lex tie-break trap A (earliest index wins):
    #    Multiple subsets yield identical max value 120 and residue r:
    #    [0, g+1] -> value 60+60=120 vs [1, g+2] -> value 60+60=120 vs [0, g+2] -> 120
    #    Expected MUST be [0, g+1]!
    lex_items_a = [[1, 9, 0] for _ in range(g + 4)]
    lex_items_a[0] = [60, 3, 1]
    lex_items_a[1] = [60, 3, 1]
    lex_items_a[g] = [50, 3, (r - 1) % m]
    lex_items_a[g + 1] = [60, 3, (r - 1) % m]
    lex_items_a[g + 2] = [60, 3, (r - 1) % m]
    lex_items_a[g + 3] = [120, 4, r]  # single item at end with same max value 120 -> loses to [0, g+1]!

    # 4. Lex tie-break trap B (shorter prefix wins over zero-value extension):
    #    [0] gives value=90, tag=r; [0, g] gives value=90+0=90, tag=r+0=r.
    #    [0] < [0, g] lexicographically!
    lex_items_b = [[0, 1, 0] for _ in range(g + 2)]
    lex_items_b[0] = [90, 3, r]
    lex_items_b[g] = [0, 1, 0]

    # 5. Seeded medium instance (N=28)
    med_items = [
        [rng.randint(5, 45), rng.randint(1, 7), rng.randint(0, m - 1)]
        for _ in range(28)
    ]
    med_cap = p["cap_small"] + 12

    # 6. Large N=85 stress instance (kills O(2^N) brute force within timeout_s=2.0, runs in ~0.04s for DP)
    large_items = [
        [rng.randint(10, 90), rng.randint(2, 9), rng.randint(0, m - 1)]
        for _ in range(85)
    ]
    large_cap = p["cap_large"]

    return [
        {
            "check_id": "empty_and_infeasible",
            "calls": [
                {"args": [[], 10, m, r, g], "expect_val": []},
                {"args": [infeasible_items, 10, m, r, g], "expect_val": []},
                {"args": [greedy_items, 0, m, r, g], "expect_val": []},
            ],
        },
        {
            "check_id": "greedy_trap_mod_and_gap",
            "calls": [
                {
                    "args": [greedy_items, 10, m, r, g],
                    "expect_val": _oracle_solve(greedy_items, 10, m, r, g),
                }
            ],
        },
        {
            "check_id": "lex_tiebreak_earliest_index",
            "calls": [
                {
                    "args": [lex_items_a, 10, m, r, g],
                    "expect_val": _oracle_solve(lex_items_a, 10, m, r, g),
                }
            ],
        },
        {
            "check_id": "lex_tiebreak_shorter_prefix_zero_val",
            "calls": [
                {
                    "args": [lex_items_b, 10, m, r, g],
                    "expect_val": _oracle_solve(lex_items_b, 10, m, r, g),
                }
            ],
        },
        {
            "check_id": "seeded_medium_instance",
            "calls": [
                {
                    "args": [med_items, med_cap, m, r, g],
                    "expect_val": _oracle_solve(med_items, med_cap, m, r, g),
                }
            ],
        },
        {
            "check_id": "large_n85_complexity_stress",
            "calls": [
                {
                    "args": [large_items, large_cap, m, r, g],
                    "expect_val": _oracle_solve(large_items, large_cap, m, r, g),
                    "timeout_s": 2.0,
                }
            ],
        },
    ]


def reference_solution(instance: TaskInstance) -> str:
    return '''def solve_mod_knapsack_lex(
    items: list[list[int]],
    cap: int,
    mod_m: int,
    target_r: int,
    min_gap: int,
) -> list[int]:
    n = len(items)
    if n == 0 or cap <= 0 or mod_m <= 0 or min_gap < 1:
        return []
    target_r %= mod_m
    NEG = -10**18
    dp = [[[NEG] * mod_m for _ in range(cap + 1)] for _ in range(n + 1)]

    for i in range(n - 1, -1, -1):
        val, wt, tag = items[i]
        t_mod = tag % mod_m
        next_i = i + min_gap if (i + min_gap) <= n else n
        nxt_skip = dp[i + 1]
        nxt_take = dp[next_i]
        cur = dp[i]
        for w in range(cap + 1):
            row_cur = cur[w]
            row_skip = nxt_skip[w]
            for r in range(mod_m):
                best = row_skip[r]
                if wt <= w:
                    if t_mod == r and val > best:
                        best = val
                    rem_r = (r - t_mod) % mod_m
                    sub = nxt_take[w - wt][rem_r]
                    if sub != NEG and val + sub > best:
                        best = val + sub
                row_cur[r] = best

    best_total = dp[0][cap][target_r]
    if best_total == NEG:
        return []

    ans: list[int] = []
    i, w, r, rem_val = 0, cap, target_r, best_total
    while i < n:
        val, wt, tag = items[i]
        t_mod = tag % mod_m
        took = False
        if wt <= w:
            if t_mod == r and val == rem_val:
                ans.append(i)
                return ans
            next_i = i + min_gap if (i + min_gap) <= n else n
            rem_r = (r - t_mod) % mod_m
            sub = dp[next_i][w - wt][rem_r]
            if sub != NEG and val + sub == rem_val:
                ans.append(i)
                w -= wt
                r = rem_r
                rem_val -= val
                i = next_i
                took = True
        if not took:
            i += 1
    return ans
'''


def strict_alternative_solution(instance: TaskInstance) -> str:
    """Distinct valid implementation using top-down LRU-memoized suffix DP."""
    return '''from functools import lru_cache


def solve_mod_knapsack_lex(
    items: list[list[int]],
    cap: int,
    mod_m: int,
    target_r: int,
    min_gap: int,
) -> list[int]:
    n = len(items)
    if n == 0 or cap <= 0 or mod_m <= 0 or min_gap < 1:
        return []
    target_r %= mod_m
    NEG = -10**18
    vals = [x[0] for x in items]
    wts = [x[1] for x in items]
    mods = [x[2] % mod_m for x in items]

    @lru_cache(maxsize=None)
    def best_suffix(i: int, w: int, r: int) -> int:
        if i >= n:
            return NEG
        res = best_suffix(i + 1, w, r)
        wt = wts[i]
        if wt <= w:
            v = vals[i]
            tm = mods[i]
            if tm == r and v > res:
                res = v
            sub = best_suffix(i + min_gap, w - wt, (r - tm) % mod_m)
            if sub != NEG and v + sub > res:
                res = v + sub
        return res

    total = best_suffix(0, cap, target_r)
    if total == NEG:
        return []

    out: list[int] = []
    i, w, r, need = 0, cap, target_r, total
    while i < n:
        wt = wts[i]
        if wt <= w:
            v = vals[i]
            tm = mods[i]
            if tm == r and v == need:
                out.append(i)
                break
            sub = best_suffix(i + min_gap, w - wt, (r - tm) % mod_m)
            if sub != NEG and v + sub == need:
                out.append(i)
                w -= wt
                r = (r - tm) % mod_m
                need -= v
                i += min_gap
                continue
        i += 1
    return out
'''


def buggy_mutants(instance: TaskInstance) -> dict[str, str]:
    ref = reference_solution(instance)
    bruteforce = '''def solve_mod_knapsack_lex(items, cap, mod_m, target_r, min_gap):
    n = len(items)
    if n == 0 or cap <= 0:
        return []
    target_r %= mod_m
    best_val = -1
    best_seq = []
    def dfs(i, w, r, v, seq):
        nonlocal best_val, best_seq
        if seq and r == target_r:
            if v > best_val or (v == best_val and seq < best_seq):
                best_val = v
                best_seq = list(seq)
        for j in range(i, n):
            val, wt, tag = items[j]
            if wt <= w:
                seq.append(j)
                dfs(j + min_gap, w - wt, (r + tag) % mod_m, v + val, seq)
                seq.pop()
    dfs(0, cap, 0, 0, [])
    return best_seq
'''
    greedy = '''def solve_mod_knapsack_lex(items, cap, mod_m, target_r, min_gap):
    if not items or cap <= 0:
        return []
    target_r %= mod_m
    order = sorted(range(len(items)), key=lambda i: (-items[i][0] / max(1, items[i][1]), i))
    chosen = []
    rem = cap
    for idx in order:
        if items[idx][1] <= rem and all(abs(idx - c) >= min_gap for c in chosen):
            chosen.append(idx)
            rem -= items[idx][1]
    chosen.sort()
    if chosen and sum(items[i][2] for i in chosen) % mod_m == target_r:
        return chosen
    return []
'''
    wrong_lex = ref.replace(
        "if t_mod == r and val == rem_val:\n                ans.append(i)\n                return ans",
        "pass",
    ).replace(
        "if not took:\n            i += 1",
        "if not took:\n            if wt <= w and t_mod == r and val == rem_val:\n                ans.append(i)\n                return ans\n            i += 1",
    )
    return {
        "mutant_bruteforce_timeout": bruteforce,
        "mutant_greedy_heuristic": greedy,
        "mutant_wrong_lex_prefix": wrong_lex,
    }
